"""Warm-start implicit feedback. All model statistics are fit on training edges."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


def read_split(path):
    rows = {}
    with Path(path).open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            user, *items = map(int, line.split())
            if user in rows or len(set(items)) != len(items):
                raise ValueError(f"{path}:{line_no}: duplicate user row or repeated item")
            rows[user] = items
    return {u: items for u, items in rows.items() if items}


def holdout(train, fraction, seed):
    """Reserve a random fraction of train while keeping all entities in train."""
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be in (0, 1)")
    counts = Counter(i for row in train.values() for i in row)
    users = np.array(list(train), dtype=np.int64)
    offsets = np.cumsum([0] + [len(row) for row in train.values()])
    n = round(offsets[-1] * fraction)
    if n < 1:
        raise ValueError("Too few training edges to reserve validation data")
    order = np.random.default_rng(seed).permutation(offsets[-1])
    owners = np.searchsorted(offsets[1:], order, side="right")
    valid = defaultdict(set)
    for owner, edge in zip(owners, order):
        u = int(users[owner])
        row = train[u]
        if len(row) - len(valid[u]) <= 1:
            continue
        item = row[edge - offsets[owner]]
        if counts[item] > 1:
            valid[u].add(item)
            counts[item] -= 1
            n -= 1
            if n == 0:
                break
    if n:
        raise ValueError("Cannot reserve requested fraction without cold users/items")
    remaining = {u: [i for i in row if i not in valid[u]] for u, row in train.items()}
    return remaining, {int(u): sorted(row) for u, row in valid.items() if row}


class Interactions:
    def __init__(self, train, val, test):
        if not train or not val or not test:
            raise ValueError("Train, validation and test must all be nonempty")
        self.users = sorted(train)
        self.items = sorted({i for row in train.values() for i in row})
        user_ids = {u: n for n, u in enumerate(self.users)}
        item_ids = {i: n for n, i in enumerate(self.items)}

        def encode(rows):
            try:
                return {user_ids[u]: [item_ids[i] for i in items] for u, items in rows.items()}
            except KeyError as error:
                raise ValueError(f"Unknown user or item outside training set: {error}") from error

        self.train_U2I = encode(train)
        self.val = encode(val)
        self.test = encode(test)
        self.seen = {u: set(row) for u, row in self.train_U2I.items()}
        self.train_I2U = defaultdict(list)
        for u, row in self.train_U2I.items():
            if len(row) == len(self.items):
                raise ValueError(f"User {self.users[u]} has no available negative item")
            v, t = set(self.val.get(u, [])), set(self.test.get(u, []))
            if self.seen[u] & (v | t) or v & t:
                raise ValueError(f"Overlapping splits for user {self.users[u]}")
            for i in row:
                self.train_I2U[i].append(u)
        self.active_train_count = np.array([len(self.train_U2I[u]) for u in range(len(self.users))])
        self.pop_train_count = np.array([len(self.train_I2U[i]) for i in range(len(self.items))])
        self.edges = np.asarray([(u, i) for u, row in self.train_U2I.items() for i in row])

    @classmethod
    def load(cls, folder, val_fraction=None, split_seed=12345):
        folder = Path(folder)
        train = read_split(folder / "train.txt")
        if val_fraction is None:
            if not (folder / "val.txt").is_file():
                raise ValueError("Supply val.txt or set --val-fraction to hold out training edges")
            val = read_split(folder / "val.txt")
        else:
            if (folder / "val.txt").exists():
                raise ValueError("Remove --val-fraction when val.txt already exists")
            train, val = holdout(train, val_fraction, split_seed)
        return cls(train, val, read_split(folder / "test.txt"))

    def adjacency(self, self_loops=False):
        """Symmetric degree normalization. Archived runs added unit self-loops."""
        u, i = torch.from_numpy(self.edges.T)
        i = i + len(self.users)
        size = len(self.users) + len(self.items)
        loops = torch.arange(size if self_loops else 0)
        row = torch.cat((u, i, loops))
        col = torch.cat((i, u, loops))
        scale = torch.bincount(row).float().rsqrt()
        with torch.sparse.check_sparse_tensor_invariants():
            return torch.sparse_coo_tensor(
                torch.stack((row, col)), scale[row] * scale[col],
                (size, size),
            ).coalesce()

    def batches(self, batch_size, rng):
        indices = rng.permutation(len(self.edges))
        for start in range(0, len(indices), batch_size):
            u, i = self.edges[indices[start:start + batch_size]].T
            j = rng.integers(len(self.items), size=len(u))
            for n, user in enumerate(u):
                while j[n] in self.seen[user]:
                    j[n] = rng.integers(len(self.items))
            yield u, i, j
