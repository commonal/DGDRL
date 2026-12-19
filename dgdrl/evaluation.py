"""Exact, batched full-catalog ranking with explicit seen-item masking."""
import math

import numpy as np
import torch


def metrics(ranking, relevant, k):
    """Return recall, binary hit rate, NDCG and the historical normalized hit count."""
    hits = [rank for rank, item in enumerate(ranking[:k]) if item in relevant]
    ideal = min(len(relevant), k)
    dcg = sum(1 / math.log2(rank + 2) for rank in hits)
    idcg = sum(1 / math.log2(rank + 2) for rank in range(ideal))
    return len(hits) / len(relevant), float(bool(hits)), dcg / idcg, len(hits) / ideal


@torch.no_grad()
def evaluate(model, targets, k, batch_size=256, mask_validation=False, predictions=None):
    model.eval()
    data = model.data
    users, items = model()
    order = sorted(targets)
    total = np.zeros(4)
    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]
        scores = users[batch] @ items.T
        rows, cols = [], []
        for row, user in enumerate(batch):
            blocked = data.train_U2I[user]
            if mask_validation:
                blocked = blocked + data.val.get(user, [])
            rows.extend([row] * len(blocked))
            cols.extend(blocked)
        scores[rows, cols] = -torch.inf
        values, indices = scores.topk(min(k, len(items)), dim=1)
        indices[values.isneginf()] = -1
        for user, ranking in zip(batch, indices.tolist()):
            valid = [x for x in ranking if x >= 0]
            total += metrics(valid, set(targets[user]), k)
            if predictions is not None:
                print(data.users[user], *(data.items[x] for x in valid), file=predictions)
    names = ("Recall", "HR", "NDCG", "legacy_HR")
    return {f"{name}@{k}": float(x) for name, x in zip(names, total / len(order))}
