import logging
import numpy as np
import random
import os
import torch
import torch.nn.functional as F

def get_logger(filename, verbosity=1, name=None):
    filename = filename + '.txt'
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter(
        "[%(asctime)s]%(message)s"
    )
    logger = logging.getLogger(name)
    logger.handlers=[]
    logger.setLevel(level_dict[verbosity])

    fh = logging.FileHandler(filename, "a")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger

def setup_seed(seed):

    os.environ['PYTHONHASHSEED']=str(seed)

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

class EarlyStopping:
    """Stop after the HR score fails to improve for the configured patience."""
    def __init__(self,logger, patience=7, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.previous_hr = -np.inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func
        self.logger=logger

    def __call__(self, score_hr, model,epoch):

        score = score_hr

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(score_hr, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')

            self.logger.info(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True

        else:
            self.best_score = score
            self.save_checkpoint(score_hr, model)
            self.counter = 0

    def save_checkpoint(self, score_hr, model):
        if self.verbose:
            self.trace_func(f'Selection HR updated ({self.previous_hr:.6f} --> {score_hr:.6f}).  Saving model ...')
            self.logger.info(f'Selection HR updated ({self.previous_hr:.6f} --> {score_hr:.6f}).  Saving model ...')
            torch.save(model.state_dict(), self.path + '/best_val_epoch.pt')
        torch.save(model.state_dict(), self.path + '/the_final_epoch.pt')
        self.previous_hr = score_hr

def split_bacth_items(items,popular):
    G1,G2=[],[]
    items_sorted=list(np.array(items)[np.argsort(np.array(popular)[items])])
    num=int(len(items_sorted)/2)
    G1.extend(items_sorted[0:num])
    G2.extend(items_sorted[num:])
    return np.array(G1),np.array(G2)

def alignment_user(x, y):
    x, y = F.normalize(x, dim=-1), F.normalize(y, dim=-1)
    return (x - y).norm(p=2, dim=1).pow(2).mean()
