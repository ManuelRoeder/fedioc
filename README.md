# Federated Attack Campaign Detection via Contrastive Encoding of Threat Indicators in Gradient Updates

Code for the paper **"Federated Attack Campaign Detection via Contrastive Encoding of Threat Indicators in Gradient Updates"** submitted to ECML-PKDD 2026 (4th Workshop on Advancements in Federated Learning - Towards Trustworthy Federated Learning).

---

## Overview

FedIoC is a federated learning framework for network intrusion detection that encodes cyber-threat campaign identity directly into client gradient updates via a supervised contrastive loss over Indicator-of-Compromise (IoC) matched flows. The server clusters clients by gradient cosine similarity to detect coordinated campaigns without sharing raw traffic data.

<p align="center">
  <img src="assets/fedioc_overview_v2.jpg" alt="FedIoC pipeline overview" width="800">
</p>

```
Client i:   g_i = g_CE + λ · g_IoC             (CE gradient + contrastive IoC gradient)
Server  :   campaigns = cluster(g_1, …, g_n)   (agglomerative clustering on cosine distance)
```

---

## Repository Structure

```
main.py                    Core training loop (`run()`) and CLI entry point
fedioc.py                  Contrastive IoC loss; client and server implementations
model.py                   MLP architecture and flat-parameter utilities
data.py                    Dataset loaders, IoC extraction, non-IID partitioning
plots.py                   Pipeline overview and multi-seed bar figures
run_multiseed.py           Table 1 — six non-SCAFFOLD rows across three seeds
run_scaffold.py            Table 1 — SCAFFOLD and SCAFFOLD+IoC rows across three seeds
capture_gradients.py       Per-round cosine matrices for the attribution figure
plot_force_graph_real.py   Renders Figure 2 from the gradient capture
requirements.txt           Pinned dependencies
```

### Core Modules

| File | Description |
|------|-------------|
| `main.py` | Core training loop (`run()`) and CLI entry point |
| `fedioc.py` | Client/server implementations: `FedIoCClient`, `FedProxClient`, `FedProxIoCClient`, `ScaffoldIoCClient`, `FedIoCServer`, `ScaffoldServer` |
| `model.py` | MLP architecture (256→128→64) and parameter utilities |
| `data.py` | Dataset loaders, IoC extraction, non-IID client partitioning |
| `plots.py` | Figure generation for paper plots (`fig_overview`, `fig_comparison_multiseed`) |

---

## Installation

```bash
pip install -r requirements.txt
```

Requires Python ≥ 3.11 and PyTorch ≥ 2.0. GPU optional but recommended for full-scale runs.

---

## Data

Download the datasets and point each runner at them with `--data_dir` (or `--ctu13_dir` / `--unsw_dir` for `run_scaffold.py`):

| Dataset | Expected path | Source |
|---------|--------------|--------|
| CTU-13 | `<data_dir>/{1,…,13}/capture*.binetflow` | [CTU Malware Capture Facility](https://www.stratosphereips.org/datasets-ctu13) |
| UNSW-NB15 | `<data_dir>/UNSW-NB15_{1,2,3,4}.csv` | [UNSW Research Data](https://research.unsw.edu.au/projects/unsw-nb15-dataset) |

The loaders expect the original CSV files in their respective directories. `sample_frac` (default 0.1) subsamples for fast development runs and matches the configuration reported in Appendix A.

---

## Reproducing Paper Results

All runners cache to JSON and skip completed `(method, seed)` pairs, so they are safe to interrupt and resume.

### Table 1 — Main Comparison

Six non-SCAFFOLD rows (Local-only, FedAvg, FedProx, FedProx+IoC, FedIoC, plus an internal IoC-oversampling ablation written to the JSON but not reported in the paper):

```bash
python run_multiseed.py --data_dir ../data/CTU-13-Dataset --dataset ctu13    --cluster_eps 0.50
python run_multiseed.py --data_dir ../data/unsw-nb15      --dataset unswnb15 --cluster_eps 0.07
```

SCAFFOLD and SCAFFOLD+IoC rows (Karimireddy et al., ICML 2020, Option II control variates):

```bash
python run_scaffold.py \
    --ctu13_dir ../data/CTU-13-Dataset \
    --unsw_dir  ../data/unsw-nb15 \
    --local_epochs 10
```

Writes `multiseed_{ctu13,unswnb15}.json` and `scaffold_ep10_{ctu13,unswnb15}.json`, and prints a LaTeX-ready summary table with mean ± SD across seeds. Pass `--no_ioc` to `run_scaffold.py` to produce the SCAFFOLD-only row.

### Figure 1 — Pipeline Overview · Figures C.1 / C.2 — Multi-Seed Bar Charts

```bash
python plots.py --out ../paper/figures/ --dataset ctu13
python plots.py --out ../paper/figures/ --dataset unswnb15
```

Reads `multiseed_{dataset}.json` from the previous step.

### Figure 2 — Single-Round Attribution Graph

```bash
python capture_gradients.py                  # → ../results/capture_seed42_ctu13.npz
python plot_force_graph_real.py              # → ../results/force_graph_real.{pdf,png}
```

The rendered figure was placed in the paper as `attribution_graph.pdf`.

---

## Hyperparameters (Appendix A)

| Setting | Default Value |
|---|---|
| Local epochs `E` | 10 |
| Local batch size `B` | 256 |
| Optimizer | η = 1×10⁻⁴ |
| FL rounds `R` | 15 |
| Clients `K` | 10 |
| Sample fraction | 0.1 |
| Contrastive weight `λ` | 1.0 |
| Contrastive temperature `τ` | 0.1 |
| Clustering threshold `ε` | 0.50 (CTU-13) / 0.07 (UNSW-NB15) |
| FedProx coefficient `μ` | 0.01 |

---

## Determinism

Each run sets `torch.manual_seed(seed)` and uses `numpy.random.default_rng(seed)` for client partitioning and IoC-coverage sampling. On the same hardware, results match exactly across re-runs.
