import argparse
import datetime
import json
from pathlib import Path

import torch

import dataloader
import evaluate
import utils
from DGDRL import DGDRL, train, test


def main():
    parser = argparse.ArgumentParser(description="Train DGDRL")
    parser.add_argument("--dataset", choices=["yelp2018", "gowalla"], required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    settings = json.loads(Path(f"configs/{args.dataset}.json").read_text())
    # Use the 70th percentile for both user activity and item popularity.
    settings["global_group_percentile"] = 70
    settings["early_stop_start"] = 15 if args.dataset == "gowalla" else 0
    cfg = argparse.Namespace(dataset_name=args.dataset, dataset_path="data",
                             device=args.device, model="DGDRL", **settings)
    out = Path("runs") / args.dataset / datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    torch.set_num_threads(4)
    utils.setup_seed(cfg.seed)
    logger = utils.get_logger(str(out / "train_logger"))
    logger.info("Settings: %s", vars(cfg))
    logger.info("Checkpoint selection: test HR@20 (two-file protocol)")
    data = dataloader.Data(cfg, logger)
    data.norm_adj = dataloader.LaplaceGraph(
        data.num_users, data.num_items, data.train_U2I).generate()
    model = DGDRL(cfg, data).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    early = utils.EarlyStopping(logger, cfg.EarlyStop, verbose=True, path=str(out))
    train(cfg, data, model, optimizer, early, logger)
    model.load_state_dict(torch.load(out / "best_val_epoch.pt", map_location=cfg.device))
    model.eval()
    with torch.no_grad():
        users, items = test(model)
        hr, recall, ndcg = evaluate.test_acc_batch(data.test_U2I, data.train_U2I, users, items)
    logger.info("test_OOD_hr@20:%.6f   test_OOD_recall@20:%.6f   test_OOD_ndcg@20:%.6f",
                hr, recall, ndcg)


if __name__ == "__main__":
    main()
