import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from dgdrl.batch_grouping import median_groups
from dgdrl.data import Interactions, holdout
from dgdrl.evaluation import evaluate, metrics
from dgdrl.model import DGDRL, ModelConfig, group_contrast, weighted_bpr
from train import parse, run

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "examples" / "toy"


class DataTests(unittest.TestCase):
    def test_no_validation_leakage(self):
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            Interactions({4: [1, 2], 9: [3]}, {4: [3]}, {4: [3]})
        with self.assertRaisesRegex(ValueError, "Unknown"):
            Interactions({4: [1], 9: [3]}, {4: [3]}, {4: [2]})
        with self.assertRaisesRegex(ValueError, "already exists"):
            Interactions.load(TOY, 0.1)

    def test_holdout_is_seeded_and_keeps_train_coverage(self):
        rows = {u: list(range(7)) for u in range(6)}
        train, val = holdout(rows, 0.25, 42)
        self.assertEqual((train, val), holdout(rows, 0.25, 42))
        self.assertEqual(set().union(*train.values()), set(range(7)))
        self.assertEqual(sum(map(len, val.values())), 10)
        for u, items in train.items():
            self.assertTrue(items)
            self.assertEqual(sorted(items + val.get(u, [])), rows[u])

    def test_train_only_graph_and_negatives(self):
        data = Interactions.load(TOY)
        a = data.adjacency().to_dense()
        torch.testing.assert_close(a, a.T)
        self.assertTrue((a.diagonal() == 0).all())
        self.assertTrue((data.adjacency(self_loops=True).to_dense().diagonal() > 0).all())
        self.assertEqual(a[0, len(data.users) + data.test[0][0]].item(), 0)
        seen = []
        for users, pos, neg in data.batches(7, np.random.default_rng(3)):
            for u, i, j in zip(users, pos, neg):
                self.assertNotIn(j, data.seen[u])
                seen.append((u, i))
        self.assertCountEqual(seen, list(map(tuple, data.edges)))


class LossTests(unittest.TestCase):
    def test_median_ties_and_deduplication(self):
        high, low = median_groups([2, 0, 1, 0, 3], [1, 2, 2, 3])
        self.assertEqual(high.tolist(), [1, 2, 3])
        self.assertEqual(low.tolist(), [0])

    def test_weighting(self):
        inactive = torch.tensor([False, False, True, True, True])
        unpopular = torch.tensor([False, True, False, True, True])
        margin = torch.zeros(5)
        ref = weighted_bpr(margin, inactive, unpopular, ModelConfig(eta=2, psi=3))
        self.assertAlmostEqual(ref.item(), 18 * math.log(2), places=5)
        cfg = ModelConfig(legacy=True, quadrant_weights=(1, 2, 3, 4))
        legacy = weighted_bpr(margin, inactive, unpopular, cfg)
        self.assertAlmostEqual(legacy.item(), -10 * math.log(.5 + 1e-7), places=5)

    def test_positive_counted_once(self):
        vec = torch.eye(2)
        loss = group_contrast(vec, vec, [0, 1], [1, 2], .4, .6, ModelConfig(temperature=1))
        self.assertAlmostEqual(loss.item(), math.log(1 + .6 / math.e), places=6)

    def test_singleton_and_archived_presets(self):
        data = Interactions.load(TOY)
        configs = [ModelConfig()] + [ModelConfig(**{
            k: v for k, v in json.loads(path.read_text()).items()
            if k in ModelConfig.__dataclass_fields__
        }) for path in (ROOT / "configs").glob("legacy-*.json")]
        self.assertEqual(len(configs), 4)
        for cfg in configs:
            model = DGDRL(data, cfg)
            for n in (1, 16):
                batch = next(data.batches(n, np.random.default_rng(5)))
                loss = model.batch_loss(*batch) + model.alignment_loss(model.alignment_pairs())
                self.assertTrue(torch.isfinite(loss))
                model.zero_grad()
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))


class PresetTests(unittest.TestCase):
    def test_cli_loads_presets_and_overrides_training_defaults(self):
        expected = {
            "yelp2018": (5, .001, 500, 10, .8, .8, .8, .8, 80, [.7, 1., .8, 1.6]),
            "gowalla": (6, .001, 50, 10, .8, .2, .6, .6, 80, [.5, .9, .8, 2.2]),
            "douban": (1, .005, .5, .1, .4, .2, .2, .6, 50, None),
        }
        for dataset, values in expected.items():
            with self.subTest(dataset=dataset):
                path = ROOT / "configs" / f"legacy-{dataset}.json"
                cli = ["--data", str(TOY), "--output", "unused", "--config", str(path)]
                args = parse(cli)
                self.assertTrue(args.legacy)
                self.assertEqual((args.layers, args.lr, args.align, args.contrast, args.alpha,
                                  args.gamma, args.beta1, args.beta2, args.percentile,
                                  args.quadrant_weights), values)
                self.assertEqual((args.epochs, args.batch_size, args.patience, args.seed),
                                 (100, 2048, 10, 12345))
                if dataset == "douban":
                    self.assertEqual((args.eta, args.psi), (1., 2.))
                self.assertEqual(parse(cli + ["--epochs", "2"]).epochs, 2)


class EvaluationTests(unittest.TestCase):
    def test_binary_hr_is_not_normalized_hit_count(self):
        recall, hr, ndcg, old = metrics([0, 1], {1, 2, 3}, 2)
        self.assertEqual((recall, hr, old), (1 / 3, 1., .5))
        self.assertAlmostEqual(ndcg, 1 / (1 + math.log2(3)))

    def test_filtered_catalog_and_raw_ids(self):
        data = Interactions({11: [4], 29: [7, 9]}, {11: [7]}, {11: [9]})
        model = DGDRL(data, ModelConfig(dim=2))
        stream = io.StringIO()
        result = evaluate(model, data.test, 20, mask_validation=True, predictions=stream)
        self.assertEqual(stream.getvalue().strip(), "11 9")
        self.assertEqual(result["Recall@20"], 1.)

    def test_best_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = ["--data", str(TOY), "--k", "3", "--predictions"]
            first, second = root / "train", root / "eval"
            result = run(parse(common + ["--output", str(first), "--epochs", "3",
                                         "--batch-size", "10", "--dim", "8"]))
            restored = run(parse(common + ["--output", str(second),
                                            "--checkpoint", str(first / "best.pt")]))
            self.assertEqual(result, restored)
            self.assertEqual((first / "predictions.txt").read_bytes(),
                             (second / "predictions.txt").read_bytes())
            history = [json.loads(line) for line in (first / "epochs.jsonl").read_text().splitlines()]
            best = max(history, key=lambda row: row["validation"]["Recall@3"])
            self.assertEqual(best["epoch"], result["best_epoch"])

    def test_patience_and_changed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("train.txt", "val.txt", "test.txt"):
                (root / name).write_bytes((TOY / name).read_bytes())
            output = root / "run"
            # K covers every candidate, so validation recall must stay at one.
            result = run(parse(["--data", str(root), "--output", str(output), "--k", "20",
                                "--patience", "1", "--epochs", "6", "--dim", "4"]))
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(len((output / "epochs.jsonl").read_text().splitlines()), 2)
            with (root / "test.txt").open("a") as file:
                file.write("\n")
            with self.assertRaisesRegex(ValueError, "Dataset files differ"):
                run(parse(["--data", str(root), "--output", str(root / "changed"),
                           "--checkpoint", str(output / "best.pt")]))


if __name__ == "__main__":
    unittest.main()
