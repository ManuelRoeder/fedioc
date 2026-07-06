"""
Sensitivity sweep for the FedIoC WAFL paper (Appendix B.1).

Sweeps λ, τ, and ε over independent grids, runs N_SEEDS seeds per point,
and saves results to sensitivity_{dataset}.json.

    python run_sensitivity.py --data_dir /data/CTU-13-Dataset --dataset ctu13 --sample_frac 0.1
    python plots.py --out ../paper/figures/  # fig_sensitivity() reads the JSON

Design
------
  λ ∈ {0.1, 0.3, 0.5, 1.0, 2.0}       — contrastive loss weight
  τ ∈ {0.05, 0.10, 0.20, 0.50}         — contrastive temperature
  ε ∈ {0.10, 0.25, 0.50, 0.75, 1.00}  — clustering distance threshold
  α ∈ {0.0, 0.05, 0.10}                — STIX staleness rate (Eq. 1.5)

3 seeds per point (faster than main experiment); primary metric: mean_ari_early.
"""

import argparse
import json
import os
from typing import List

import numpy as np

from main import LOADERS, run

# ---------------------------------------------------------------------------
# Sweep grids
# ---------------------------------------------------------------------------

LAMBDA_VALUES  = [0.1, 0.3, 0.5, 1.0, 2.0]
TAU_VALUES     = [0.05, 0.10, 0.20]              # dropped 0.50 (degenerate high-temp)
EPSILON_VALUES = [0.25, 0.50, 0.75]              # dropped extremes 0.10 (singletons) and 1.00 (all-merge)
ALPHA_VALUES   = [0.0, 0.05, 0.10]               # STIX staleness rate (Eq. 1.5)

SEEDS = [42, 7, 50]   # 3 seeds: faster than full 5-seed, enough for error bars
METRICS = ["f1", "peak_ari", "mean_ari_early", "nmi"]


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _results_file(dataset: str) -> str:
    return f"sensitivity_{dataset}.json"


def _load(dataset: str) -> dict:
    path = _results_file(dataset)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _save(dataset: str, data: dict) -> None:
    with open(_results_file(dataset), "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Single-parameter sweep
# ---------------------------------------------------------------------------

def _run_sweep(param: str, values: list, cfg_key: str,
               data_dir: str, rounds: int, n_clients: int,
               seeds: List[int], sample_frac: float,
               dataset: str, loader,
               raw: dict) -> None:
    """Run all (value, seed) combinations for one hyperparameter sweep."""
    for val in values:
        for seed in seeds:
            key = f"{param}={val}__seed{seed}"
            if key in raw:
                print(f"  [cached] {key}")
                continue
            print(f"  {key} ...")
            r = run(data_dir, rounds, n_clients,
                    cfg={cfg_key: val},
                    seed=seed, verbose=False,
                    sample_frac=sample_frac, loader=loader)
            raw[key] = {**r, "param": param, "value": val, "seed": seed}
            _save(dataset, raw)
            print(f"    mean_ARI_early={r.get('mean_ari_early', 0.0):.4f}  "
                  f"peak_ARI={r.get('peak_ari', r['ari']):.4f}")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _summarise_sweep(param: str, values: list, raw: dict) -> dict:
    """Return {value: {metric_mean, metric_std}} for a given param sweep."""
    result = {}
    for val in values:
        per_metric: dict = {m: [] for m in METRICS}
        for seed in SEEDS:
            key = f"{param}={val}__seed{seed}"
            if key not in raw:
                continue
            entry = raw[key]
            for m in METRICS:
                per_metric[m].append(entry.get(m, entry.get("ari", 0.0)))
        if not any(per_metric.values()):
            continue
        result[str(val)] = {}
        for m, vals in per_metric.items():
            arr = np.array(vals)
            result[str(val)][f"{m}_mean"] = float(np.mean(arr))
            result[str(val)][f"{m}_std"]  = float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_all(data_dir: str, rounds: int, n_clients: int,
            seeds: List[int], sample_frac: float,
            dataset: str, loader) -> None:

    raw = _load(dataset)

    sweeps = [
        ("lambda",  LAMBDA_VALUES,  "lambda_dist"),
        ("tau",     TAU_VALUES,     "tau"),
        ("epsilon", EPSILON_VALUES, "cluster_eps"),
        ("alpha",   ALPHA_VALUES,   "ioc_alpha"),
    ]

    for param, values, cfg_key in sweeps:
        print(f"\n[{param} sweep] {values}")
        _run_sweep(param, values, cfg_key,
                   data_dir, rounds, n_clients,
                   seeds, sample_frac, dataset, loader, raw)

    # Build summary block
    summary = {
        "lambda":  _summarise_sweep("lambda",  LAMBDA_VALUES,  raw),
        "tau":     _summarise_sweep("tau",     TAU_VALUES,     raw),
        "epsilon": _summarise_sweep("epsilon", EPSILON_VALUES, raw),
        "alpha":   _summarise_sweep("alpha",   ALPHA_VALUES,   raw),
        "lambda_values":  LAMBDA_VALUES,
        "tau_values":     TAU_VALUES,
        "epsilon_values": EPSILON_VALUES,
        "alpha_values":   ALPHA_VALUES,
    }
    raw["_summary"] = summary
    _save(dataset, raw)
    print(f"\nSensitivity results saved to {_results_file(dataset)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",    required=True)
    parser.add_argument("--dataset",     default="ctu13", choices=list(LOADERS))
    parser.add_argument("--rounds",      type=int,   default=15)
    parser.add_argument("--n_clients",   type=int,   default=10)
    parser.add_argument("--sample_frac", type=float, default=0.1)
    parser.add_argument("--seeds",       type=int,   nargs="+", default=SEEDS)
    args = parser.parse_args()

    loader = LOADERS[args.dataset]
    print(f"Dataset: {args.dataset}  |  Rounds: {args.rounds}  |  "
          f"Clients: {args.n_clients}  |  Seeds: {args.seeds}")
    run_all(args.data_dir, args.rounds, args.n_clients,
            args.seeds, args.sample_frac, args.dataset, loader)
