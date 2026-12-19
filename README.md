# DGDRL

**Dual-Guided Debiased Representation Learning Framework for Recommender Systems**

Accepted for publication in *ACM Transactions on Autonomous and Adaptive Systems* (TAAS).

DGDRL learns user and item embeddings from implicit feedback. It aligns pairs within each neighborhood, contrasts noisy views within and across groups, and weights positive interactions by user activity and item popularity.

This repository includes training, validation, checkpoint selection, full-catalog evaluation and example inputs. The default implementation uses the objectives described in the paper. Three [optional configurations](#earlier-configurations) reconstruct earlier experiments from training logs and surviving code. We could not verify the exact source revision and data splits for every original run. The paper's benchmark results have not been independently reproduced with this release.

## Run locally

Use Python 3.10+ with PyTorch and NumPy. We tested the CPU example with Python 3.13.12, PyTorch 2.11.0 and NumPy 2.4.4. Run these commands from the repository root. The example requires no dataset download or GPU.

~~~bash
python -m pip install -r requirements.txt
python train.py --data examples/toy --output runs/toy --epochs 3 --batch-size 10 --dim 8 --k 3 --predictions
python train.py --data examples/toy --checkpoint runs/toy/best.pt --output runs/reload --k 3 --predictions
python -m unittest discover -s tests -v
~~~

Use a fresh output directory for each run. The two toy commands should produce identical `metrics.json` and `predictions.txt` files on the same CPU environment. The toy dataset checks the pipeline only. The original module-level demonstration remains available via `python example.py`.

## Prepare data

Each dataset directory contains `train.txt`, `val.txt` and `test.txt`. Use one whitespace-delimited row per user with integer user ID followed by unique positive item IDs. The IDs can be non-contiguous. For example, user 17 interacted with three items in this split.

~~~text
17 103 52 401
~~~

The loader maps training IDs to consecutive indices. It rejects overlapping edges, unseen validation/test entities, and training users who have no negative candidate. It computes degrees, alignment pairs and graph weights using only training edges. Supply preprocessed warm-start splits. No ratings threshold or random test split is silently applied.

For **Yelp2018** and **Gowalla**, start with the corresponding directories under `OOD_Data` from [PAAC](https://github.com/miaomiao-cai2/KDD2024-PAAC). For a two-file directory, explicitly hold out validation edges from the training rows. The existing test set stays fixed. This creates a new split. It does not recover the historical validation set.

~~~bash
python train.py --data data/yelp2018 --val-fraction 0.1 --output runs/yelp --device cuda
python train.py --data data/gowalla --val-fraction 0.1 --output runs/gowalla --device cuda
~~~

The fraction is relative to the input training file. Sampling preserves at least one training edge for every user and item. Use `--split-seed` to change the split independently of the model seed. For **Douban-Movie**, supply your own processed three-file split in the same format.

~~~bash
python train.py --data data/douban --output runs/douban --device cuda
~~~

Use `--device cpu` for CPU execution. Original benchmark files, weights and user-level predictions are excluded from this repository.

## Model and training

| Component | Default | Earlier research variants |
| --- | --- | --- |
| Encoder | LightGCN, Xavier initialization, average layers 0 through L | Normal initialization, unit self-loops, average layers 1 through L |
| Batch groups | Split distinct batch IDs at the median of their training degrees, with ties in the upper group | Split sorted occurrences, deduplicate each half, apply the first coefficient to the lower half |
| Contrastive loss | Sum over anchors, positive appears once in the denominator | Mean within each group, additional positive term |
| Click prediction | Sum of BPR losses weighted by the product of user and positive-item weights | Weighted sum of four group means |
| Regularization | Squared norm of embedding parameters | Sum of sampled embedding norms |
| Checkpoint selection | Validation Recall@K | Validation legacy_HR@K |

Both paths use Adam, a uniform negative drawn outside the training history for each positive, and two independently perturbed graph views. The alignment step is performed once after the minibatches each epoch. Odd neighborhoods exclude one random neighbor for pairing only. Pair indices are built once in memory per run. An empty alignment side or contrastive subgroup contributes zero.

The defaults use 64 dimensions, 3 layers, learning rate 0.001, batch size 2048, temperature 0.2, noise magnitude 0.2, decay 0.0001, up to 400 epochs and patience 10. The ranking cutoff is 20. The model seed and the independent split seed both default to 12345. Layer count and noise magnitude are implementation choices. Use `python train.py --help` for all flags.

| Argument | Meaning | Default |
| --- | --- | --- |
| `--align`, `--contrast` | Alignment and contrastive coefficients | 100, 10 |
| `--alpha`, `--gamma` | Active-user and popular-item mixture coefficients | 0.5, 0.5 |
| `--beta1`, `--beta2` | Item and user cross-group coefficients | 0.6, 0.6 |
| `--eta`, `--psi` | Inactive-user and unpopular-item weights | 2, 2 |
| `--percentile` | Global activity and popularity cutoffs | 50 |

### Earlier configurations

The three presets share 64 dimensions, batch size 2048, temperature 0.2, noise magnitude 0.2, decay 0.0001, seed 12345, a 100-epoch limit and patience 10. Explicit training arguments override JSON defaults.

| Preset | Layers | Learning rate | Align / contrast | Alpha / gamma | Beta 1 / beta 2 | Global percentile |
| --- | ---: | ---: | --- | --- | --- | ---: |
| [Yelp2018](configs/legacy-yelp2018.json) | 5 | 0.001 | 500 / 10 | 0.8 / 0.8 | 0.8 / 0.8 | 80 |
| [Gowalla](configs/legacy-gowalla.json) | 6 | 0.001 | 50 / 10 | 0.8 / 0.2 | 0.6 / 0.6 | 80 |
| [Douban-Movie](configs/legacy-douban.json) | 1 | 0.005 | 0.5 / 0.1 | 0.4 / 0.2 | 0.2 / 0.6 | 50 |

~~~bash
python train.py --data data/yelp2018 --val-fraction 0.1 --config configs/legacy-yelp2018.json --output runs/yelp-legacy --device cuda
python train.py --data data/gowalla --val-fraction 0.1 --config configs/legacy-gowalla.json --output runs/gowalla-legacy --device cuda
python train.py --data data/douban --config configs/legacy-douban.json --output runs/douban-legacy --device cuda
~~~

We inferred the global percentiles from surviving data loaders. The logged cross-group parameters `lambda2` and `lambda1` correspond to the item coefficient `beta1` and the user coefficient `beta2`, respectively. The earlier code uses the first mixture coefficient for the lower-count half.

Yelp2018 uses weights `[0.7, 1.0, 0.8, 1.6]` and Gowalla uses `[0.5, 0.9, 0.8, 2.2]`. They apply to the mean loss in each of four groups, ordered as active/popular, active/unpopular, inactive/popular and inactive/unpopular. These explicit weights take precedence over eta and psi. Douban-Movie uses eta = 1 and psi = 2, giving weights `[1, 2, 1, 2]`.

Some earlier loaders read the test file during validation. This release requires disjoint validation and test edges for every preset. Scores from a newly generated validation split may differ from historical logs.

## Evaluation and outputs

Ranking uses exact inner products over the entire training catalog, masking training items at validation and both training and validation items at test. Metrics are macro averages over users with targets. Recall divides hits by target count. HR is one if there is at least one hit and zero otherwise. NDCG uses binary gains and logarithmic discounts. For comparison with older logs, `legacy_HR` divides the number of hits by the smaller of K and target count. These two hit metrics have different meanings.

- `config.json` records effective settings, package versions, split sizes and input checksums.
- `epochs.jsonl` records training losses and validation metrics for each epoch.
- `best.pt` holds the best model state, model settings and split identifiers. Reload restores the model and split settings and checks the input files. Pass the same `--k` to compare test metrics at the same cutoff.
- `metrics.json` records the selected epoch, validation and final test metrics.
- `--predictions` writes ranked original item IDs per test user to `predictions.txt`. Keep these files private when working with real data.

## Acknowledgments

The earlier routines build on [KDD 2024 PAAC](https://github.com/miaomiao-cai2/KDD2024-PAAC). We thank its authors. Third-party code and datasets remain subject to their respective terms.


