"""
Experimental SCAFFOLD + FedIoC run on CTU-13 and UNSW-NB15.

Uses the best configs identified from the drift and eps sweeps:
  CTU-13:    lr=1e-4, lambda=1.0, eps=0.50
  UNSW-NB15: lr=1e-4, lambda=1.0, eps=0.07

Runs 3 seeds per dataset, saves results incrementally to
scaffold_ep{local_epochs}_{dataset}.json.

    python run_scaffold.py \
        --ctu13_dir  /data/CTU-13-Dataset \
        --unsw_dir   /data/unsw-nb15 \
        --local_epochs 10 --rounds 15 --sample_frac 0.1
"""

import argparse
import json
import os
from typing import List

import numpy as np
import torch

from data import load_ctu13, load_unswnb15
from fedioc import ScaffoldIoCClient, ScaffoldServer
from main import DEFAULT_CFG, EARLY_WINDOW, _build_data, evaluate, cluster_metrics
from model import MLP, flat_params

SEEDS   = [42, 7, 50]
METRICS = ["f1", "peak_ari", "mean_ari_early", "nmi"]

DATASET_CONFIGS = {
    "ctu13": {
        "loader":      load_ctu13,
        "lr":          1e-4,
        "lambda_dist": 1.0,
        "cluster_eps":  0.50,
    },
    "unswnb15": {
        "loader":      load_unswnb15,
        "lr":          1e-4,
        "lambda_dist": 1.0,
        "cluster_eps":  0.07,
    },
}


# ---------------------------------------------------------------------------
# Training loop (replaces main.run() — needed for SCAFFOLD's c_global broadcast)
# ---------------------------------------------------------------------------

def run_scaffold(
    data_dir: str, rounds: int, n_clients: int,
    cfg: dict, seed: int, sample_frac: float, loader,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng    = np.random.default_rng(seed)
    torch.manual_seed(seed)

    client_dfs, scaler, X_test, y_test, true_labels = _build_data(
        data_dir, n_clients, seed, sample_frac=sample_frac, loader=loader
    )
    input_dim    = X_test.shape[1]
    global_model = MLP(input_dim).to(device)

    clients = [ScaffoldIoCClient(i, cdf, scaler, device, cfg)
               for i, cdf in enumerate(client_dfs)]
    server  = ScaffoldServer(global_model, cfg)

    ari_history = []
    final = {"f1": 0.0, "ari": 0.0, "nmi": 0.0}

    for t in range(1, rounds + 1):
        global_weights = flat_params(global_model).clone()
        c_server       = server.c_global.clone()

        ioc_mask = rng.random(n_clients) < 1.0  # all clients use IoC
        results  = [
            c.local_train(global_weights, current_round=t,
                          use_ioc=bool(ioc_mask[i]), c_server=c_server)
            for i, c in enumerate(clients)
        ]
        gradients = [r[0] for r in results]
        delta_cs  = [r[1] for r in results]

        cluster_labels, _ = server.step(gradients, delta_cs)
        cm = cluster_metrics(true_labels, cluster_labels)
        f1 = evaluate(global_model, X_test, y_test, device)
        ari_history.append(cm["ARI"])
        final = {"f1": f1, "ari": cm["ARI"], "nmi": cm["NMI"]}
        print(f"  Round {t:3d} | F1={f1:.4f} | ARI={cm['ARI']:.4f} | NMI={cm['NMI']:.4f}")

    early = ari_history[:EARLY_WINDOW]
    final["peak_ari"]       = float(max(ari_history))
    final["mean_ari_early"] = float(np.mean(early))
    final["ari_history"]    = [float(v) for v in ari_history]
    return final


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _results_file(dataset: str, local_epochs: int, ioc: bool) -> str:
    tag = "scaffold" if ioc else "scaffold_only"
    return f"{tag}_ep{local_epochs}_{dataset}.json"


def _load(dataset: str, local_epochs: int, ioc: bool) -> dict:
    path = _results_file(dataset, local_epochs, ioc)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _save(dataset: str, local_epochs: int, ioc: bool, data: dict) -> None:
    with open(_results_file(dataset, local_epochs, ioc), "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Aggregation + table
# ---------------------------------------------------------------------------

def _aggregate(raw: dict) -> dict:
    collected = {m: [] for m in METRICS}
    for key, v in raw.items():
        if "__seed" not in key:
            continue
        for m in METRICS:
            collected[m].append(v.get(m, 0.0))
    summary = {"n_seeds": len(collected["f1"])}
    for m, vals in collected.items():
        arr = np.array(vals)
        summary[f"{m}_mean"] = float(np.mean(arr))
        summary[f"{m}_std"]  = float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)
    return summary


def _print_summary(dataset: str, summary: dict, local_epochs: int, ioc: bool) -> None:
    def pm(m, s): return f"{m:.3f} +/- {s:.2f}"
    label = "SCAFFOLD+FedIoC" if ioc else "SCAFFOLD (no IoC)"
    print(f"\n{'=' * 65}")
    print(f"  {label}  |  dataset={dataset}  local_epochs={local_epochs}")
    print(f"  Mean ARI (R1-7): {pm(summary['mean_ari_early_mean'], summary['mean_ari_early_std'])}")
    print(f"  Peak ARI:        {pm(summary['peak_ari_mean'], summary['peak_ari_std'])}")
    print(f"  F1:              {pm(summary['f1_mean'], summary['f1_std'])}")
    print(f"  NMI:             {pm(summary['nmi_mean'], summary['nmi_std'])}")
    print(f"{'=' * 65}\n")


# ---------------------------------------------------------------------------
# Per-dataset runner
# ---------------------------------------------------------------------------

def run_dataset(
    dataset: str, data_dir: str,
    rounds: int, n_clients: int,
    seeds: List[int], sample_frac: float,
    local_epochs: int, ioc: bool,
) -> None:
    dcfg   = DATASET_CONFIGS[dataset]
    loader = dcfg["loader"]
    cfg    = {
        **DEFAULT_CFG,
        "local_epochs": local_epochs,
        "lr":           dcfg["lr"],
        "lambda_dist":  dcfg["lambda_dist"] if ioc else 0.0,
        "cluster_eps":   dcfg["cluster_eps"],
    }

    raw   = _load(dataset, local_epochs, ioc)
    total = len(seeds)
    done  = sum(1 for k in raw if "__seed" in k)
    key_prefix = "SCAFFOLD_FedIoC" if ioc else "SCAFFOLD_only"

    print(f"\n[{dataset}] lr={cfg['lr']}  lambda={cfg['lambda_dist']}  "
          f"eps={cfg['cluster_eps']}  local_epochs={local_epochs}")

    for seed in seeds:
        key = f"{key_prefix}__seed{seed}"
        if key in raw:
            print(f"  [cached] {key}")
            done += 1
            continue
        print(f"  [{done + 1}/{total}] {key} ...")
        result = run_scaffold(data_dir, rounds, n_clients, cfg, seed, sample_frac, loader)
        result["seed"] = seed
        raw[key] = result
        _save(dataset, local_epochs, ioc, raw)
        print(f"    -> mean_ARI={result['mean_ari_early']:.4f}  "
              f"peak_ARI={result['peak_ari']:.4f}  "
              f"F1={result['f1']:.4f}  NMI={result['nmi']:.4f}")
        done += 1

    summary = _aggregate(raw)
    raw["_summary"] = summary
    _save(dataset, local_epochs, ioc, raw)
    _print_summary(dataset, summary, local_epochs, ioc)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctu13_dir",    required=True,  help="Path to CTU-13-Dataset")
    parser.add_argument("--unsw_dir",     required=True,  help="Path to unsw-nb15")
    parser.add_argument("--local_epochs", type=int,   default=10)
    parser.add_argument("--rounds",       type=int,   default=15)
    parser.add_argument("--n_clients",    type=int,   default=10)
    parser.add_argument("--sample_frac",  type=float, default=0.1)
    parser.add_argument("--seeds",        type=int,   nargs="+", default=SEEDS)
    parser.add_argument("--dataset",      choices=["ctu13", "unswnb15", "both"],
                        default="both")
    parser.add_argument("--no_ioc",       action="store_true",
                        help="Run SCAFFOLD without IoC contrastive loss")
    args = parser.parse_args()

    datasets = (["ctu13", "unswnb15"] if args.dataset == "both"
                else [args.dataset])
    dirs     = {"ctu13": args.ctu13_dir, "unswnb15": args.unsw_dir}
    ioc      = not args.no_ioc
    label    = "SCAFFOLD+FedIoC" if ioc else "SCAFFOLD (no IoC)"

    print(f"{label} | local_epochs={args.local_epochs}  "
          f"rounds={args.rounds}  seeds={args.seeds}  "
          f"datasets={datasets}")

    for ds in datasets:
        run_dataset(
            ds, dirs[ds],
            args.rounds, args.n_clients,
            args.seeds, args.sample_frac,
            args.local_epochs, ioc,
        )
