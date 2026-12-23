import torch
import torch.nn.functional as F
import datetime
import math
from tqdm import tqdm

import dataloader
import evaluate
import metrics
import utils


class DGDRL(torch.nn.Module):
    def __init__(self, config, data):
        super(DGDRL, self).__init__()

        self.data=data
        self.emb_size = config.emb_size
        self.decay = config.decay
        self.layers = config.layers
        self.device = torch.device(config.device)
        self.eps = config.eps
        self.cl_rate = config.cl_rate
        self.temperature = config.temperature
        self.pop_train=data.pop_train_count
        self.active_train=data.active_train_count
        self.lambda1=config.lambda1
        self.lambda2=config.lambda2

        self.w_active_pop = config.f1
        self.w_active_unpop =config.f2
        self.w_inactive_pop = config.f3
        self.w_inactive_unpop = config.f4

        self.alpha=config.alpha
        self.gamma=config.gamma

        self.num_users = data.num_users
        self.num_items = data.num_items
        self.adj = data.norm_adj.to(self.device)
        self.active_users_set = self.data.active_user_ids
        self.popular_items_set = self.data.popular_item_ids
        self.batch_size=config.batch_size

        user_emb_weight = torch.nn.init.normal_(torch.empty(
            self.num_users, self.emb_size), mean=0, std=0.1)
        item_emb_weight = torch.nn.init.normal_(torch.empty(
            self.num_items, self.emb_size), mean=0, std=0.1)
        self.user_embeddings = torch.nn.Embedding(
            self.num_users, self.emb_size, _weight=user_emb_weight)
        self.item_embeddings = torch.nn.Embedding(
            self.num_items, self.emb_size, _weight=item_emb_weight)

    def forward(self, perturbed=False):
        ego_embeddings = torch.cat([self.user_embeddings.weight, self.item_embeddings.weight], dim=0)

        all_emb = []

        for _ in range(self.layers):
            ego_embeddings = torch.sparse.mm(self.adj, ego_embeddings)
            if perturbed:
                random_noise = torch.rand_like(ego_embeddings).to(self.device)
                ego_embeddings = ego_embeddings + torch.sign(ego_embeddings) * F.normalize(random_noise,
                                                                                           dim=1) * self.eps
            all_emb = all_emb + [ego_embeddings]
        all_emb = torch.stack(all_emb, dim=1)
        all_emb = torch.mean(all_emb, dim=1)
        user_emb, item_emb = torch.split(
            all_emb, [self.num_users, self.num_items])
        return user_emb, item_emb

    def bpr_loss(self, user_emb, pos_emb, neg_emb):
        pos_score = torch.mul(user_emb, pos_emb).sum(dim=1)
        neg_score = torch.mul(user_emb, neg_emb).sum(dim=1)
        bpr_loss = - \
            torch.log(10e-8 + torch.sigmoid(pos_score - neg_score)).mean()

        l2_loss = torch.norm(user_emb, p=2) + torch.norm(pos_emb, p=2)
        l2_loss = self.decay * l2_loss

        return bpr_loss, l2_loss

    def cl_loss(self, u_idx, i_idx, j_idx):

        u_idx = torch.tensor(u_idx)
        i_idx = torch.tensor(i_idx)
        bacth_pop,batch_unpop=utils.split_bacth_items(i_idx,self.pop_train)
        bacth_active,batch_unactive=utils.split_bacth_items(u_idx,self.active_train)
        bacth_active=torch.tensor(bacth_active)
        bacth_active=torch.unique(bacth_active).type(torch.long).to(self.device)
        batch_unactive = torch.tensor(batch_unactive)
        batch_unactive = torch.unique(batch_unactive).type(torch.long).to(self.device)

        bacth_pop=torch.tensor(bacth_pop)
        bacth_pop = torch.unique(bacth_pop).type(torch.long).to(self.device)
        batch_unpop=torch.tensor(batch_unpop)
        batch_unpop = torch.unique(batch_unpop).type(torch.long).to(self.device)

        user_view_1, item_view_1 = self.forward(perturbed=True)
        user_view_2, item_view_2 = self.forward(perturbed=True)

        active_cl = self.alpha * metrics.InfoNCE_i(
            user_view_1[bacth_active], user_view_2[bacth_active],user_view_2[batch_unactive], self.temperature,self.lambda1)

        inactive_cl = (1 - self.alpha) * metrics.InfoNCE_i(
            user_view_1[batch_unactive], user_view_2[batch_unactive],user_view_2[bacth_active], self.temperature,self.lambda1)
        user_cl_loss = (active_cl + inactive_cl) * self.cl_rate

        item_cl_pop=self.gamma*metrics.InfoNCE_i(item_view_1[bacth_pop], item_view_2[bacth_pop],item_view_2[batch_unpop], self.temperature,self.lambda2)
        item_cl_unpop=(1-self.gamma)*metrics.InfoNCE_i(item_view_1[batch_unpop], item_view_2[batch_unpop],item_view_2[bacth_pop], self.temperature,self.lambda2)
        item_cl_loss=(item_cl_pop+item_cl_unpop)* self.cl_rate
        cl_loss = user_cl_loss + item_cl_loss
        return cl_loss, user_cl_loss,item_cl_loss

    def batch_loss(self, u_idx, i_idx, j_idx):
        user_embedding, item_embedding = self.forward(perturbed=False)
        user_emb = user_embedding[u_idx]
        pos_emb = item_embedding[i_idx]
        neg_emb = item_embedding[j_idx]

        bpr_loss, l2_loss = self.refined_weighted_bpr_loss(user_emb, pos_emb, neg_emb, u_idx, i_idx)
        cl_loss, user_cl_loss, item_cl_loss = self.cl_loss(u_idx, i_idx, j_idx)
        batch_loss = bpr_loss+l2_loss+cl_loss
        return batch_loss, bpr_loss, l2_loss, cl_loss, user_cl_loss, item_cl_loss

    def refined_weighted_bpr_loss(self, user_emb, pos_emb, neg_emb, u_idx, i_idx):

        u_idx_tensor = torch.tensor(u_idx, dtype=torch.long, device=self.device)
        i_idx_tensor = torch.tensor(i_idx, dtype=torch.long, device=self.device)

        pos_score = torch.mul(user_emb, pos_emb).sum(dim=1)
        neg_score = torch.mul(user_emb, neg_emb).sum(dim=1)
        base_loss = - \
            torch.log(10e-8 + torch.sigmoid(pos_score - neg_score))

        is_active_user = torch.zeros_like(u_idx_tensor, dtype=torch.bool)
        is_popular_item = torch.zeros_like(i_idx_tensor, dtype=torch.bool)

        active_users_set = set(self.data.active_user_ids)
        popular_items_set = set(self.data.popular_item_ids)

        for i in range(len(u_idx_tensor)):
            if u_idx_tensor[i].item() in active_users_set:
                is_active_user[i] = True
            if i_idx_tensor[i].item() in popular_items_set:
                is_popular_item[i] = True

        active_pop_mask = is_active_user & is_popular_item
        active_unpop_mask = is_active_user & ~is_popular_item
        inactive_pop_mask = ~is_active_user & is_popular_item
        inactive_unpop_mask = ~is_active_user & ~is_popular_item

        loss_active_pop = (base_loss[active_pop_mask].sum()) / (active_pop_mask.sum() + 1e-9)
        loss_active_unpop = (base_loss[active_unpop_mask].sum()) / (active_unpop_mask.sum() + 1e-9)
        loss_inactive_pop = (base_loss[inactive_pop_mask].sum()) / (inactive_pop_mask.sum() + 1e-9)
        loss_inactive_unpop = (base_loss[inactive_unpop_mask].sum()) / (inactive_unpop_mask.sum() + 1e-9)

        bpr_loss = (self.w_active_pop * loss_active_pop +
                    self.w_active_unpop * loss_active_unpop +
                    self.w_inactive_pop * loss_inactive_pop +
                    self.w_inactive_unpop * loss_inactive_unpop)

        l2_loss = self.decay * (torch.norm(user_emb, p=2) + torch.norm(pos_emb, p=2)+torch.norm(neg_emb, p=2))

        return bpr_loss, l2_loss

def test(model):
    user_embedding, item_embedding = model.forward()
    return user_embedding.detach().cpu().numpy(), item_embedding.detach().cpu().numpy()

def train(config, data, model, optimizer, early_stopping, logger,train_step=1):
    model.train()
    G1, G2,G3,G4 = dataloader.get_groups(data)

    for epoch in range(config.num_epoch):
        start = datetime.datetime.now()
        train_res = {
            'bpr_loss': 0.0,
            'emb_loss': 0.0,
            'cl_loss':0.0,
            'batch_loss': 0.0 ,
            'align_loss':0.0 ,
        }

        with tqdm(total=math.ceil(len(data.training_data) / config.batch_size), desc=f'Epoch {epoch}',
                  unit='batch')as pbar:
            for n, batch in enumerate(dataloader.next_batch_pairwise(data, config.batch_size)):
                user_idx, pos_idx, neg_idx = batch
                batch_loss, bpr_loss, l2_loss, cl_loss, user_cl_loss, item_cl_loss= model.batch_loss(
                    user_idx, pos_idx, neg_idx)
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                train_res['bpr_loss']+= bpr_loss.item()
                train_res['emb_loss'] += l2_loss.item()
                train_res['batch_loss'] += batch_loss.item()
                train_res['cl_loss']+= cl_loss.item()
                pbar.set_postfix({'loss (batch)': batch_loss.item()})
                pbar.update(1)
        train_res['bpr_loss'] = train_res['bpr_loss'] / math.ceil(len(data.training_data) / config.batch_size)
        train_res['emb_loss'] = train_res['emb_loss'] / math.ceil(len(data.training_data) / config.batch_size)
        train_res['batch_loss'] = train_res['batch_loss'] / math.ceil(len(data.training_data) / config.batch_size)
        train_res['cl_loss'] = train_res['cl_loss'] / math.ceil(len(data.training_data) / config.batch_size)

        user_emb, item_emb = model.forward()
        for _ in range(train_step):
            user_align_loss=utils.alignment_user(user_emb[G3], user_emb[G4]) * config.align_reg
            item_align_loss = utils.alignment_user(item_emb[G1], item_emb[G2]) * config.align_reg
            align_loss=user_align_loss+item_align_loss
            optimizer.zero_grad()
            align_loss.backward()
            optimizer.step()
            train_res['align_loss'] += align_loss.item()
        train_res['align_loss'] = train_res['align_loss'] / math.ceil(len(data.training_data) / config.batch_size)

        training_logs = 'epoch: %d, ' % epoch
        for name, value in train_res.items():
            training_logs += name + ':' + '%.6f' % value + ' '
        logger.info(training_logs)
        trin_time = datetime.datetime.now()

        model.eval()
        with torch.no_grad():
            user_embedding, item_embedding = test(model)
            val_hr,val_recall, val_ndcg = evaluate.test_acc_batch(
            data.val_U2I, data.train_U2I, user_embedding, item_embedding)
        logger.info('val_hr@20:{:.6f}   val_recall@20:{:.6f}   val_ndcg@20:{:.6f}   train_time:{}s   test_tiem:{}s'.format(
            val_hr, val_recall, val_ndcg, (trin_time-start).seconds, (datetime.datetime.now() - trin_time).seconds))

        # Gowalla starts checkpoint selection at epoch 15.
        if epoch >= config.early_stop_start:
            early_stopping(val_hr, model, epoch)
            if early_stopping.early_stop:
                logger.info("Early stopping")
                break
