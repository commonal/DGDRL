from collections import defaultdict
import pandas as pd
import numpy as np
import torch
import random
import os
import utils

class Data(object):
    def __init__(self, config, logger):
        self.dataset_name=config.dataset_name
        self.dataset_path = '/'.join((config.dataset_path,
                                     config.dataset_name))
        self.num_neg = config.bpr_num_neg
        (self.num_users, self.num_items, self.train_U2I, self.training_data, self.test_U2I,self.active_train_count,
         self.pop_train_count, _ ,self.test_I2U,self.train_I2U,self.val_U2I,self.test_iid_U2I,
         self.val_sum,self.test_iid_sum)= self.load_data()
        logger.info('num_users:{:d}   num_items:{:d}   density:{:.6f}%'.format(
            self.num_users, self.num_items, _/self.num_items/self.num_users*100))

        user_interactions = np.array(self.active_train_count)
        user_threshold = np.percentile(user_interactions, config.global_group_percentile)
        self.active_user_ids = set(np.where(user_interactions >= user_threshold)[0])

        item_interactions = np.array(self.pop_train_count)
        item_threshold = np.percentile(item_interactions, config.global_group_percentile)
        self.popular_item_ids = set(np.where(item_interactions >= item_threshold)[0])

    def filter_invalid_users(self):

        valid_users = set()

        for user in self.train_U2I:

            if len(self.train_U2I[user]) > 0 and \
                    user in self.test_U2I and len(self.test_U2I[user]) > 0:
                valid_users.add(user)

        self.train_U2I = {u: items for u, items in self.train_U2I.items() if u in valid_users}
        self.test_U2I = {u: items for u, items in self.test_U2I.items() if u in valid_users}
        self.val_U2I = {u: items for u, items in self.val_U2I.items() if u in valid_users}
        self.test_iid_U2I = {u: items for u, items in self.test_iid_U2I.items() if u in valid_users}

        self.num_users = max(self.num_users, max(valid_users) + 1) if valid_users else self.num_users

        print(f"Users after filtering: {len(valid_users)}")
    def load_data(self):
        training_data = []
        num_items, num_users = 0, 0
        train_num, test_num = 0, 0
        train_interation = []
        train_users=[]
        train_U2I, test_U2I,test_I2U,train_I2U= defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        train_file = pd.read_table(
            self.dataset_path + '/train.txt', header=None)
        test_file = pd.read_table(self.dataset_path + '/test.txt', header=None)

        for l in range(len(train_file)):
            line = train_file.iloc[l, 0]
            text = line.split(" ")

            text = list(map(lambda x: int(x), text))
            uid = int(text[0])
            num_users = max(num_users, uid)
            items = text[1:]
            if len(items) == 0:
                continue
            train_interation.extend(items)
            train_users.extend([uid]*len(items))
            num_items = max(num_items, max(items))
            train_num = train_num + len(items)
            train_U2I[uid].extend(items)
            for item in items:
                training_data.append([uid, item])
                train_I2U[item].append(uid)

        for l in range(len(test_file)):
            line = test_file.iloc[l, 0]
            text = line.split(" ")
            text = list(map(lambda x: int(x), text))
            uid = int(text[0])
            num_users = max(num_users, uid)
            items = text[1:]
            test_num = test_num + len(items)
            num_items = max(num_items, max(items))
            test_U2I[uid].extend(items)
            for item in items:
                test_I2U[item].append(uid)

        if self.dataset_name=='amazon-book.new' or self.dataset_name=='tencent.new' or self.dataset_name=='yelp2018.new':
            val_U2I,test_iid_U2I=defaultdict(list),defaultdict(list)
            val_sum,test_iid_sum=0,0
            val_file=pd.read_table(self.dataset_path + '/test.txt', header=None)
            test_iid_file=pd.read_table(self.dataset_path + '/test_id.txt', header=None)
            for l in range(len(val_file)):
                line = val_file.iloc[l, 0]
                text = line.split(" ")
                text = list(map(lambda x: int(x), text))
                uid = int(text[0])
                num_users = max(num_users, uid)
                items = text[1:]
                val_sum = val_sum + len(items)
                num_items = max(num_items, max(items))
                val_U2I[uid].extend(items)
            for l in range(len(test_iid_file)):
                line = test_iid_file.iloc[l, 0]
                text = line.split(" ")
                text = list(map(lambda x: int(x), text))
                uid = int(text[0])
                num_users = max(num_users, uid)
                items = text[1:]
                test_iid_sum = test_iid_sum + len(items)
                num_items = max(num_items, max(items))
                test_iid_U2I[uid].extend(items)
        elif self.dataset_name=='meituan' or self.dataset_name=='douban.new' or self.dataset_name=='amazon_art' or self.dataset_name=='yahoo.new':
            val_U2I=defaultdict(list)
            val_sum=0
            val_file=pd.read_table(self.dataset_path + '/val.txt', header=None)
            for l in range(len(val_file)):
                line = val_file.iloc[l, 0]
                text = line.split(" ")
                text = list(map(lambda x: int(x), text))
                uid = int(text[0])
                num_users = max(num_users, uid)
                items = text[1:]
                val_sum = val_sum + len(items)
                num_items = max(num_items, max(items))
                val_U2I[uid].extend(items)
            test_iid_U2I=test_U2I
            test_iid_sum=0
        else:

            # The two-file protocol uses test targets for checkpoint selection.
            val_U2I = test_U2I
            test_iid_U2I=test_U2I
            val_sum,test_iid_sum=0,0

        num_users = num_users + 1
        num_items = num_items + 1

        training_data = [
            val for val in training_data for i in range(self.num_neg)]

        user_series = pd.Series(train_users)
        user_vc = user_series.value_counts(sort=False)
        user_vc.sort_index(inplace=True)

        active_train = []
        for user_id in range(num_users):
            if user_id in user_vc.index:
                active_train.append(user_vc[user_id])
            else:
                active_train.append(0)

        ps = pd.Series(train_interation)
        vc = ps.value_counts(sort=False)
        vc.sort_index(inplace=True)
        pop_train = []

        if num_items == len(np.unique(np.array(train_interation))):

            print("yes")
            for item in range(num_items):
                pop_train.append(vc[item])
        else:
            for item in range(num_items):
                if item not in list(vc.index):
                    pop_train.append(0)
                else:
                    pop_train.append(vc[item])
        return num_users, num_items, train_U2I, training_data, test_U2I,active_train, pop_train, train_num+test_num+val_sum+test_iid_sum,test_I2U,train_I2U,val_U2I,test_iid_U2I,val_sum,test_iid_sum

    def bc_loss_data(self):
        pop_user = {key: len(value) for key, value in self.train_U2I.items()}
        pop_item = {key: len(value) for key, value in self.train_I2U.items()}

        sorted_pop_user = list(set(list(pop_user.values())))
        sorted_pop_item = list(set(list(pop_item.values())))
        sorted_pop_user.sort()
        sorted_pop_item.sort()

        self.n_user_pop = len(sorted_pop_user)
        self.n_item_pop = len(sorted_pop_item)

        user_idx = {}
        item_idx = {}
        for i, item in enumerate(sorted_pop_user):
            user_idx[item] = i
        for i, item in enumerate(sorted_pop_item):
            item_idx[item] = i

        self.user_pop_idx = np.zeros(self.num_users, dtype=int)
        self.item_pop_idx = np.zeros(self.num_items, dtype=int)
        for key, value in pop_user.items():
            self.user_pop_idx[key] = user_idx[value]
        for key, value in pop_item.items():
            self.item_pop_idx[key] = item_idx[value]

        if self.dataset_name=='ml-1m':
            split=[50]
        elif self.dataset_name=='Yelp2018':
            split=[10]
        elif self.dataset_name=='douban-book':
            split=[22]
        elif self.dataset_name=='gowalla':
            split=[22]
        elif self.dataset_name=='amazon-book':
            split=[33]
        elif self.dataset_name=='ml-20m':
            split=[100]
        elif self.dataset_name=='addressa':
            split=[30]

        unpopular_item=[]
        popular_item=[]
        for item,pop in enumerate(self.pop_train_count):
            if pop <=split[0]:
                unpopular_item.append(item)
            else:
                popular_item.append(item)
        return unpopular_item,popular_item

class Graph(object):

    def __init__(self, num_users, num_items, train_U2I,gama):
        self.num_users = num_users
        self.num_items = num_items
        self.train_U2I = train_U2I
        self.gama=gama

    def to_edge(self):

        train_U, train_I = [], []

        for u, items in self.train_U2I.items():
            train_U.extend([u] * len(items))
            train_I.extend(items)

        train_U = np.array(train_U)
        train_I = np.array(train_I)

        row = np.concatenate([train_U, train_I + self.num_users])
        col = np.concatenate([train_I + self.num_users, train_U])

        edge_weight = np.ones_like(row).tolist()

        edge_index = np.stack([row, col]).tolist()

        return train_U, train_I, edge_index, edge_weight

class LaplaceGraph(Graph):

    def __init__(self, num_users, num_items, train_U2I,gama=0.5):
        Graph.__init__(self, num_users, num_items, train_U2I,gama)

    def generate(self):
        graph_u, graph_i, edge_index, edge_weight = self.to_edge()
        edge_index = torch.tensor(edge_index, dtype=torch.long)
        edge_weight = torch.tensor(edge_weight, dtype=torch.float32)
        edge_index, edge_weight = self.add_self_loop(edge_index, edge_weight)
        original_adj = self.mat(edge_index, edge_weight)
        edge_index, edge_weight = self.norm(edge_index, edge_weight)
        norm_adj = self.mat(edge_index, edge_weight)
        return  norm_adj

    def add_self_loop(self, edge_index, edge_weight):
        """ add self-loop """

        loop_index = torch.arange(0, self.num_nodes, dtype=torch.long)
        loop_index = loop_index.unsqueeze(0).repeat(2, 1)
        loop_weight = torch.ones(self.num_nodes, dtype=torch.float32)
        edge_index = torch.cat([edge_index, loop_index], dim=-1)
        edge_weight = torch.cat([edge_weight, loop_weight], dim=-1)

        return edge_index, edge_weight

    def norm(self, edge_index, edge_weight):
        """ D^{-1/2} * A * D^{-1/2}"""

        row, col = edge_index[0], edge_index[1]

        deg = torch.zeros(self.num_nodes, dtype=torch.float32)
        deg = deg.scatter_add(0, col, edge_weight)
        deg_inv_sqrt = deg.pow(-1*self.gama)

        deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)

        edge_weight = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

        return edge_index, edge_weight

    @property
    def num_nodes(self):
        return self.num_users + self.num_items

    def mat(self, edge_index, edge_weight):
        return torch.sparse.FloatTensor(edge_index, edge_weight, torch.Size([self.num_nodes, self.num_nodes]))

from random import shuffle,choice

def next_batch_pairwise(data,batch_size):
    training_data = data.training_data
    shuffle(training_data)
    batch_id = 0
    data_size = len(training_data)
    while batch_id < data_size:
        if batch_id + batch_size <= data_size:
            users = [training_data[idx][0] for idx in range(batch_id, batch_size + batch_id)]
            items = [training_data[idx][1] for idx in range(batch_id, batch_size + batch_id)]
            batch_id += batch_size
        else:
            users = [training_data[idx][0] for idx in range(batch_id, data_size)]
            items = [training_data[idx][1] for idx in range(batch_id, data_size)]
            batch_id = data_size
        u_idx, i_idx, j_idx = [], [], []
        item_list = list(range(data.num_items))
        for i, user in enumerate(users):
            i_idx.append(items[i])
            u_idx.append(user)
            neg_item = choice(item_list)
            while neg_item in data.train_U2I[user]:
                neg_item = choice(item_list)
            j_idx.append(neg_item)
        yield u_idx, i_idx, j_idx

def user_items_2_group_pop(data):
    G1,G2=[],[]
    for u in data.train_U2I.keys():
        items=data.train_U2I[u]
        items_sorted=list(np.array(items)[np.argsort(np.array(data.pop_train_count)[items])])
        if len(items)%2!=0:
            items_sorted=np.delete(items_sorted,random.sample(range(len(items_sorted)),1)[0])
        num=int(len(items_sorted)/2)
        G1.extend(items_sorted[0:num])
        G2.extend(items_sorted[num:])
    return np.array(G1),np.array(G2)

def item_users_2_group_act(data, min_users=1):

    G1, G2 = [], []
    for i in data.train_I2U.keys():
        users = data.train_I2U[i]
        if len(users) < min_users:
            continue

        users_sorted = list(np.array(users)[np.argsort(np.array(data.active_train_count)[users])])

        if len(users_sorted) % 2 != 0:
            users_sorted.pop(random.choice(range(len(users_sorted))))
        num = len(users_sorted) // 2
        G1.extend(users_sorted[:num])
        G2.extend(users_sorted[num:])
    return np.array(G1), np.array(G2)

def save_groups(G1, G2, G3, G4, dataset_name="default", cache_dir="cache"):

    os.makedirs(cache_dir, exist_ok=True)

    filename = os.path.join(cache_dir, f"{dataset_name}_saved_groups.npz")
    np.savez(filename, G1=G1, G2=G2, G3=G3, G4=G4)

def load_groups(dataset_name="default", cache_dir="cache"):

    filename = os.path.join(cache_dir, f"{dataset_name}_saved_groups.npz")
    if not os.path.exists(filename):
        raise FileNotFoundError(f"No cached file found for dataset: {dataset_name}")
    loaded = np.load(filename)
    return loaded['G1'], loaded['G2'], loaded['G3'], loaded['G4']

def get_groups(data, force_reload=False, cache_dir="cache"):

    dataset_name=data.dataset_name
    filename = os.path.join(cache_dir, f"{dataset_name}_saved_groups.npz")

    if not force_reload and os.path.exists(filename):
        print(f"Loading cached group data for dataset: {dataset_name}...")
        return load_groups(dataset_name, cache_dir)

    print(f"Generating new group data for dataset: {dataset_name}...")
    G1, G2 = user_items_2_group_pop(data)
    G3, G4 = item_users_2_group_act(data)
    save_groups(G1, G2, G3, G4, dataset_name, cache_dir)
    return G1, G2, G3, G4
