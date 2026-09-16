# Nasdaq order flow and 100 ms midprice prediction

![Nasdaq ITCH](https://img.shields.io/badge/TotalView--ITCH-5.0-16324F?style=flat-square)
![Order book](https://img.shields.io/badge/Order_book-L3_%E2%86%92_top--10_L2-245474?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-multiclass-168AAD?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-sequence_models-2A9D8F?style=flat-square)

A cancellation and a trade can leave the same displayed quantity at the best bid. Does knowing which event reduced the queue improve a forecast of the midprice 100 milliseconds later?

This study compares two LightGBM models at the same points in the trading day. The first uses depth, price distances and imbalance across the ten best levels on each side. The second adds recent submissions, cancellations, executions and replacements from Nasdaq TotalView-ITCH 5.0. The comparison covers ten equities on August 30, 2019, the development day used for model selection.

## Order flow by stock and time of day

![Difference in log loss between the static and order-flow models for ten stocks in thirteen half-hour intervals](reports/figures/message_flow_heatmap.svg)

Each cell shows the static model's log loss minus the loss after adding order flow. Both models use temperature scaling fitted on July data. The difference was positive in all 130 stock–interval pairs. Average reductions ranged from 0.05034 for MU to 0.10404 for NVDA.

Giving each cell equal weight yields a mean reduction of **0.07664**. Omitting one stock at a time gives a range of 0.07360–0.07957. Omitting one half-hour at a time across all stocks gives 0.07631–0.07715. Both checks use fixed predictions.

The 95% bootstrap interval [0.07285, 0.08052] comes from 10,000 draws that resample individual cells. Stocks can move together within a half-hour, and adjacent intervals can be correlated. This interval only describes variation within the August session. The two later sessions remain reserved for evaluation.

## Development results

On August 30, 1,967,271 sampled observations had a full 100-state history and an eligible target. The labels were 9.4% down, 81.0% stationary and 9.6% up. The table pools observations and uses model probabilities before temperature scaling.

| Model | Inputs | Macro-F1 | MCC | Directional AUC | Log loss ↓ |
|---|---|---:|---:|---:|---:|
| Training class prior | Class frequencies | 0.2983 | 0.0000 | 0.5000 | 0.6215 |
| Logistic | Depth imbalance | 0.2983 | 0.0000 | 0.6073 | 0.6374 |
| Logistic | Message flow | 0.3290 | 0.0661 | 0.7049 | 0.5777 |
| LightGBM | Static book | 0.3804 | 0.1776 | 0.7378 | 0.5503 |
| LightGBM | Message flow | 0.4304 | 0.2339 | 0.7898 | 0.5108 |
| LightGBM | Static book + message flow | 0.5044 | 0.3229 | 0.8201 | 0.4800 |
| LightGBM | All 382 model inputs | 0.5231 | 0.3470 | 0.8331 | 0.4662 |

Adding message flow to the static book reduced pooled log loss by 0.07027 (12.8%). After temperature scaling, the pooled reduction was 0.07309. The heatmap gives the same weight to quiet and busy intervals, which brings the mean to 0.07664. The full model reduced log loss by 25.0% relative to the training class prior.

Directional AUC averages two one-vs-rest AUCs, one for down moves and one for up moves. When the full model predicted the most likely class, recall was 23.5% for down moves, 96.9% for stationary observations and 23.5% for up moves. Roughly 71% of moves in either direction received a stationary prediction.

The [original experiment](reports/data) compared midprices in floating point, so some moves of exactly half a tick could fall into the stationary class. New runs compare prices in units of $0.00005 to preserve that boundary. All reported scores predate this correction.

<details>
<summary>Model comparisons, feature ablations and score deciles</summary>

![Log loss and directional AUC for nine baselines and models](reports/figures/model_benchmark.svg)

Removing book order-flow imbalance raised log loss by 0.00932. Removing timing features raised it by 0.00323. The changes after removing liquidity or lifecycle features were both about 0.00026.

![Change in development log loss after removing each feature group](reports/figures/ablation.svg)

The score is P(up) − P(down). Its Spearman correlation with the 100 ms midprice change divided by the current spread was 0.3370. The top and bottom deciles differed by 0.525 spreads. These midprice changes exclude fills, fees and execution latency.

![Average spread-normalized midprice change in each score decile](reports/figures/signal_deciles.svg)

</details>

## Data and experimental design

| 2019 sessions | Role |
|---|---|
| Jan 30, Mar 27, Jul 30 | Two expanding training folds. The final fit reserves the last 30% of July observations per stock for early stopping and calibration |
| Aug 30 | Development evaluation and model selection |
| Oct 30, Dec 30 | Reconstructed and checked for data quality. Excluded from model fitting and scoring |

The full-market scan processed 1,945,911,839 messages and closed 1,017,775,016 order references with zero reported lifecycle violations. The replay recorded 63,723,762 order book states across ten stocks at a depth of ten price levels per side. Selection requires common stocks present on all six dates and ranks them by activity on January 30. This conditions the sample on availability throughout the study.

```mermaid
flowchart LR
    A[ITCH messages] --> B[Live orders by ID]
    B --> C[Top 10 price levels]
    C --> D[Static book features]
    B --> E[Order flow over 10 ms to 1 s]
    D --> F[Matched forecasts]
    E --> F
    C --> G[Midprice at 100 ms]
    F --> H[Log loss by stock and time]
    G --> H
```

1. [Replay](src/equity_lob/reconstruction) maps each order reference to a live order, applies partial executions and cancellations, and carries the side and symbol through replacements. A second pass hashes each state and compares fingerprints by chunk, symbol and day with those of the stored book.
2. [Features](src/equity_lob/features) use windows from 10 ms to 1 s. Exchange sequence numbers exclude later messages with the same timestamp. A deterministic hash samples about one in five updates. Of 422 numeric features, 382 enter the full model.
3. [Labels](src/equity_lob/features/labels.py) use the last book state at or before the 100 ms horizon. A move of at least half a tick in either direction sets the up or down label. Horizons reaching the close are excluded.
4. [Training](src/equity_lob/modeling) fits preprocessing statistics on the three training days. The two tuning folds share those statistics. Model comparisons use the same eligible observations, paired by stock, date and half-hour for the block analysis.

## Reproduce the analysis

With Python 3.11 or later, run these commands from the repository root to check the exported metrics and regenerate the figures without downloading market data or training a model.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
equity-lob verify-results
equity-lob figures
python -m pytest -q
```

`verify-results` checks daily totals, class counts, pooled loss and accuracy across 32 model and calibration combinations. It recomputes five paired comparisons from the saved block losses, including the bootstrap intervals. The exported tables contain aggregates. Recomputing AUC from individual predictions requires a model run.

<details>
<summary>Run the CPU pipeline from raw ITCH files</summary>

The six compressed files in the [Nasdaq sample archive](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/) total 25.4 GB. Reconstruction downloads missing files and checks their sizes and gzip integrity. Allow additional space for Parquet partitions, feature matrices and fitted models. The default free-space check is 30 GiB before each download, reconstruction or feature partition.

```bash
equity-lob reconstruct
equity-lob features --fit-transforms
equity-lob train-cpu
equity-lob evaluate-cpu
equity-lob verify-results --run
equity-lob figures --run
```

For a single session, use `equity-lob reconstruct --dates 2019-08-30`. The full study requires all six dates.

The default `features.direction_rule` in [configs/research.yaml](configs/research.yaml) is `itch_units`. To reproduce the original label convention, set it to `legacy_float` and start again at the features step. Both runs share the raw files and reconstructed books. Each rule has its own features, model cache and outputs under `artifacts/<direction_rule>/` and `data/processed/`. Use `--run` to read the active rule's reports. The checked-in tables stay separate.

</details>

<details>
<summary>Optional sequence models and tests</summary>

The [PyTorch implementation](src/equity_lob/sequence_models) includes DeepLOB, a temporal convolutional network and a hybrid book-and-flow model. The table above covers CPU models only. After generating the features, run the sequence experiments on a CUDA host.

```bash
python -m pip install -e ".[dev,sequence]"
python -m pytest -q
equity-lob build-shards
equity-lob train-sequence --device cuda
```

</details>
