"""DGDRL encoder, preference weighting and bilateral objectives."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .alignment import alignment_user
from .batch_grouping import median_groups, split_bacth_items
from .contrastive import InfoNCE_i
from .grouping import item_users_2_group_act, user_items_2_group_pop


@dataclass(frozen=True)
class ModelConfig:
    dim: int = 64
    layers: int = 3
    eps: float = 0.2
    temperature: float = 0.2
    align: float = 100.
    contrast: float = 10.
    decay: float = 1e-4
    alpha: float = 0.5
    gamma: float = 0.5
    beta1: float = 0.6
    beta2: float = 0.6
    eta: float = 2.
    psi: float = 2.
    percentile: float = 50.
    legacy: bool = False
    quadrant_weights: tuple | None = None

    def __post_init__(self):
        if self.dim < 1 or self.layers < 1 or self.temperature <= 0:
            raise ValueError("dim, layers and temperature must be positive")
        if not 0 <= self.percentile <= 100 or not all(0 <= p <= 1 for p in (self.alpha, self.gamma)):
            raise ValueError("Invalid percentile or mixture coefficient")
        if min(self.beta1, self.beta2, self.eta, self.psi, self.eps, self.decay,
               self.align, self.contrast) < 0:
            raise ValueError("Negative loss weights or noise scale")
        if self.quadrant_weights is not None and (not self.legacy or len(self.quadrant_weights) != 4):
            raise ValueError("Four explicit quadrant weights require a legacy configuration")


def weighted_bpr(margin, inactive, unpopular, cfg):
    """One margin per positive edge. Group index = 2 * inactive + unpopular."""
    if not cfg.legacy:
        weights = torch.where(inactive, cfg.eta, 1.) * torch.where(unpopular, cfg.psi, 1.)
        return (weights * F.softplus(-margin)).sum()
    weights = cfg.quadrant_weights or (1., cfg.psi, cfg.eta, cfg.eta * cfg.psi)
    losses = -(torch.sigmoid(margin) + 1e-7).log()
    group = 2 * inactive.long() + unpopular.long()
    masks = group[:, None] == torch.arange(4, device=group.device)
    means = (masks * losses[:, None]).sum(0) / masks.sum(0).clamp_min(1)
    return means @ margin.new_tensor(weights)


def group_contrast(first, second, ids, counts, mix, beta, cfg):
    if cfg.legacy:
        # The early implementation assigned the first coefficient to the lower half.
        groups = [np.unique(g) for g in split_bacth_items(ids, counts)]
    else:
        groups = median_groups(ids, counts)
    a, b = [torch.as_tensor(g, device=first.device, dtype=torch.long) for g in groups]

    def direction(own, other):
        if own.numel() == 0:
            return first.new_zeros(())
        if cfg.legacy:
            return InfoNCE_i(first[own], second[own], second[other], cfg.temperature, beta)
        queries = F.normalize(first[own], dim=1)
        keys = F.normalize(second[own], dim=1)
        logits = queries @ keys.T / cfg.temperature
        positive = logits.diagonal()
        if beta and other.numel():
            cross = queries @ F.normalize(second[other], dim=1).T / cfg.temperature
            logits = torch.cat((logits, cross + np.log(beta)), dim=1)
        return (logits.logsumexp(1) - positive).sum()

    return mix * direction(a, b) + (1 - mix) * direction(b, a)


class DGDRL(nn.Module):
    def __init__(self, data, cfg):
        super().__init__()
        self.cfg = cfg
        self.data = data
        self.users = nn.Parameter(torch.empty(len(data.users), cfg.dim))
        self.items = nn.Parameter(torch.empty(len(data.items), cfg.dim))
        for weight in (self.users, self.items):
            if cfg.legacy:
                nn.init.normal_(weight, std=0.1)
            else:
                nn.init.xavier_uniform_(weight)
        self.register_buffer("adj", data.adjacency(self_loops=cfg.legacy), persistent=False)
        for name, counts in (("inactive", data.active_train_count), ("unpopular", data.pop_train_count)):
            low = counts < np.percentile(counts, cfg.percentile)
            self.register_buffer(name, torch.from_numpy(low), persistent=False)

    def forward(self, perturb=False):
        x = torch.cat((self.users, self.items))
        pooled = 0 if self.cfg.legacy else x
        for _ in range(self.cfg.layers):
            x = torch.sparse.mm(self.adj, x)
            if perturb:
                x = x + self.cfg.eps * x.sign() * F.normalize(torch.rand_like(x), dim=1)
            pooled = pooled + x
        count = self.cfg.layers if self.cfg.legacy else self.cfg.layers + 1
        return (pooled / count).split((len(self.users), len(self.items)))

    def batch_loss(self, u, i, j):
        cfg = self.cfg
        users, items = self()
        ui, ii, ji = [torch.as_tensor(ids, device=users.device) for ids in (u, i, j)]
        a, p, n = users[ui], items[ii], items[ji]
        click = weighted_bpr((a * (p - n)).sum(1), self.inactive[ui], self.unpopular[ii], cfg)
        if cfg.legacy:
            penalty = sum(x.norm() for x in (a, p, n))
        else:
            penalty = self.users.square().sum() + self.items.square().sum()
        loss = click + cfg.decay * penalty
        if cfg.contrast:
            u1, i1 = self(perturb=True)
            u2, i2 = self(perturb=True)
            cl_user = group_contrast(u1, u2, u, self.data.active_train_count, cfg.alpha, cfg.beta2, cfg)
            cl_item = group_contrast(i1, i2, i, self.data.pop_train_count, cfg.gamma, cfg.beta1, cfg)
            loss = loss + cfg.contrast * (cl_user + cl_item)
        return loss

    def alignment_pairs(self):
        # Construct once per run. Never reuse a cache from another training split.
        pairs = user_items_2_group_pop(self.data) + item_users_2_group_act(self.data)
        return tuple(torch.as_tensor(x, dtype=torch.long, device=self.users.device) for x in pairs)

    def alignment_loss(self, pairs):
        users, items = self()
        i, j, u, v = pairs
        loss = users.new_zeros(())
        if i.numel():
            loss = loss + alignment_user(items[i], items[j])
        if u.numel():
            loss = loss + alignment_user(users[u], users[v])
        return self.cfg.align * loss
