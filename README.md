# DGDRL

**Dual-Guided Debiased Representation Learning Framework for Recommender Systems**

PyTorch implementation of our paper accepted by *ACM Transactions on Autonomous and Adaptive Systems (TAAS)*.

![DGDRL combines neighborhood alignment, group-aware contrastive learning and preference-weighted click prediction.](docs/architecture.png)

## Setup

Use Python 3.10 or 3.11 and CUDA-enabled PyTorch. Run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Datasets

| Dataset | Users | Items | Train | Test |
| --- | ---: | ---: | ---: | ---: |
| [Yelp2018](data/yelp2018) | 31,668 | 38,048 | 1,371,166 | 190,240 |
| [Gowalla](data/gowalla) | 29,858 | 40,981 | 822,465 | 204,905 |

## Training

```bash
# Yelp2018
python train.py --dataset yelp2018

# Gowalla
python train.py --dataset gowalla
```

## Acknowledgments

We thank the [PAAC authors](https://github.com/miaomiao-cai2/KDD2024-PAAC) for sharing their code and datasets.
