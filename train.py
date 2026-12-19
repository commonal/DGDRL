"""Train DGDRL and evaluate the best validation checkpoint."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, fields
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from dgdrl.data import Interactions
from dgdrl.evaluation import evaluate
from dgdrl.model import DGDRL, ModelConfig


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, help="Optional JSON defaults; CLI overrides them")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--val-fraction", type=float)
    parser.add_argument("--split-seed", type=int, default=12345)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--predictions", action="store_true")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a saved run instead of training")
    for field in fields(ModelConfig):
        if field.name == "legacy":
            parser.add_argument("--legacy", action="store_true")
        elif field.name == "quadrant_weights":
            parser.add_argument("--quadrant-weights", nargs=4, type=float)
        else:
            parser.add_argument("--" + field.name, type=field.type, default=field.default)
    config = parser.parse_known_args(argv)[0].config
    if config:
        defaults = json.loads(config.read_text(encoding="utf-8"))
        allowed = {f.name for f in fields(ModelConfig)} | {"epochs", "patience", "lr", "batch_size", "seed"}
        if defaults.keys() - allowed:
            parser.error(f"Unknown configuration keys: {defaults.keys() - allowed}")
        parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if min(args.epochs, args.patience, args.lr, args.batch_size, args.eval_batch_size, args.k) <= 0:
        parser.error("Epochs, patience, learning rate, batch sizes and k must be positive")
    return args


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def step(optimizer, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def fit(args, model, data, rng, info):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    pairs = model.alignment_pairs() if model.cfg.align else None
    monitor = ("legacy_HR" if model.cfg.legacy else "Recall") + f"@{args.k}"
    best, best_epoch = -math.inf, 0
    path = args.output / "best.pt"
    with (args.output / "epochs.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.
            for count, batch in enumerate(data.batches(args.batch_size, rng), 1):
                loss = model.batch_loss(*batch)
                step(optimizer, loss)
                total += loss.item()
            align = 0.
            if pairs is not None and (pairs[0].numel() or pairs[2].numel()):
                loss = model.alignment_loss(pairs)
                step(optimizer, loss)
                align = loss.item()
            val = evaluate(model, data.val, args.k, args.eval_batch_size)
            record = dict(epoch=epoch, mean_batch_loss=total / count, alignment=align, validation=val)
            print(json.dumps(record), file=log, flush=True)
            print(f"epoch={epoch} val_{monitor}={val[monitor]:.6f}", flush=True)
            if val[monitor] > best:
                best, best_epoch = val[monitor], epoch
                torch.save(dict(state=model.state_dict(), epoch=epoch, validation=val,
                                monitor=monitor, **info), path)
            elif epoch - best_epoch >= args.patience:
                break
    return torch.load(path, map_location="cpu", weights_only=True)


def run(args):
    saved = None
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        args.val_fraction = saved["split"]["val_fraction"]
        args.split_seed = saved["split"]["split_seed"]
        cfg = ModelConfig(**saved["model"])
    else:
        cfg = ModelConfig(**{f.name: getattr(args, f.name) for f in fields(ModelConfig)})
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    data = Interactions.load(args.data, args.val_fraction, args.split_seed)
    hashes = {name: hashlib.sha256((args.data / name).read_bytes()).hexdigest()
              for name in ("train.txt", "val.txt", "test.txt") if (args.data / name).exists()}
    split = dict(val_fraction=args.val_fraction, split_seed=args.split_seed, sha256=hashes)
    if saved and saved["split"] != split:
        raise ValueError("Dataset files differ from the checkpoint")
    model = DGDRL(data, cfg).to(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    info = dict(model=asdict(cfg), split=split)
    record = dict(**info, users=len(data.users), items=len(data.items), train_edges=len(data.edges),
                  val_edges=sum(map(len, data.val.values())), test_edges=sum(map(len, data.test.values())),
                  torch=str(torch.__version__), numpy=np.__version__, device=args.device, k=args.k)
    if saved is None:
        record.update(seed=args.seed, lr=args.lr, batch_size=args.batch_size,
                      epochs=args.epochs, patience=args.patience)
    else:
        record.update(checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    write_json(args.output / "config.json", record)
    if saved is None:
        saved = fit(args, model, data, rng, info)
    model.load_state_dict(saved["state"])
    target = args.output / "predictions.txt"
    with (target.open("w", encoding="utf-8") if args.predictions else nullcontext()) as stream:
        test = evaluate(model, data.test, args.k, args.eval_batch_size,
                        mask_validation=True, predictions=stream)
    result = dict(best_epoch=saved["epoch"], monitor=saved["monitor"],
                  validation=saved["validation"], test=test)
    write_json(args.output / "metrics.json", result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run(parse())
