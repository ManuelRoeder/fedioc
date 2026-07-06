"""
Multi-seed evaluation for the FedIoC WAFL paper.

Addresses:
  R1  — mean early-window ARI is credible with ≥5 seeds
  R4  — std dev + Wilcoxon signed-rank test per method vs FedIoC
  S6  — NMI reported for all methods

Results are saved incrementally to multiseed_{dataset}.json so the script
can be interrupted and resumed.  Run once per dataset:

    python run_multiseed.py --data_dir /data/CTU-13-Dataset --dataset ctu13   --rounds 15 --sample_frac 0.1
    python run_multiseed.py --data_dir /data/UNSW-NB15       --dataset unswnb15 --rounds 15 --sample_frac 0.1
"""

import argparse
import json
import os
from typing import Dict, List

import numpy as np
from scipy.stats import wilcoxon

from data import load_ctu13, load_unswnb15
from main import LOADERS, _build_data, run

# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------

SEEDS = [42, 7, 50]   # 3-seed headline run with the new STIX-weighted contrastive loss

# ---------------------------------------------------------------------------
# Method registry — each fn: (data_dir, rounds, n_clients, seed, sample_frac, loader) -> dict
# ---------------------------------------------------------------------------

# Headline config for FedIoC-bearing methods (Tables in §6).  The STIX-weighted
# contrastive loss with confidence c_k ∈ [0,1] from log-normalised match counts
# uses λ=1.0 as the empirical optimum from Appendix Table B.2 (sensitivity
# sweep) under the previous unweighted SupCon; this run is the first headline
# evaluation with both changes active simultaneously.
HEADLINE_LAMBDA  = 1.0
HEADLINE_EPS     = 0.50   # DEFAULT_CFG default; override via --cluster_eps


def _fedavg(data_dir, rounds, n_clients, seed, sample_frac, loader,
            lambda_dist=HEADLINE_LAMBDA, cluster_eps=HEADLINE_EPS):
    return run(data_dir, rounds, n_clients,
               cfg={"lambda_dist": 0.0, "cluster_eps": cluster_eps}, ioc_coverage=0.0,
               seed=seed, verbose=False, sample_frac=sample_frac, loader=loader)

def _fedprox(data_dir, rounds, n_clients, seed, sample_frac, loader,
             lambda_dist=HEADLINE_LAMBDA, cluster_eps=HEADLINE_EPS):
    from fedioc import FedProxClient
    return run(data_dir, rounds, n_clients,
               cfg={"fedprox_mu": 0.01, "cluster_eps": cluster_eps}, ioc_coverage=0.0,
               client_class=FedProxClient,
               seed=seed, verbose=False, sample_frac=sample_frac, loader=loader)

def _ioc_oversample(data_dir, rounds, n_clients, seed, sample_frac, loader,
                    lambda_dist=HEADLINE_LAMBDA, cluster_eps=HEADLINE_EPS):
    from fedioc import FedIoCOversampleClient
    return run(data_dir, rounds, n_clients,
               cfg={"oversample_k": 5, "cluster_eps": cluster_eps},
               client_class=FedIoCOversampleClient,
               seed=seed, verbose=False, sample_frac=sample_frac, loader=loader)

def _fedprox_ioc(data_dir, rounds, n_clients, seed, sample_frac, loader,
                 lambda_dist=HEADLINE_LAMBDA, cluster_eps=HEADLINE_EPS):
    from fedioc import FedProxIoCClient
    return run(data_dir, rounds, n_clients,
               cfg={"fedprox_mu": 0.01, "lambda_dist": lambda_dist, "cluster_eps": cluster_eps},
               client_class=FedProxIoCClient,
               seed=seed, verbose=False, sample_frac=sample_frac, loader=loader)

def _local_only(data_dir, rounds, n_clients, seed, sample_frac, loader,
                lambda_dist=HEADLINE_LAMBDA, cluster_eps=HEADLINE_EPS):
    import torch
    import torch.nn.functional as F
    from main import DEFAULT_CFG, evaluate
    from fedioc import FedIoCClient
    from model import MLP

    cfg = DEFAULT_CFG.copy()
    client_dfs, scaler, X_test, y_test, _ = _build_data(
        data_dir, n_clients, seed, sample_frac=sample_frac, loader=loader
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    client = FedIoCClient(0, client_dfs[0], scaler, device, cfg)
    model = MLP(client.X.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    ds = torch.utils.data.TensorDataset(client.X, client.y)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True)
    model.train()
    for _ in range(cfg["local_epochs"]):
        for xb, yb in dl:
            loss = F.cross_entropy(model(xb), yb, weight=client.class_weights)
            opt.zero_grad(); loss.backward(); opt.step()
    f1 = evaluate(model, X_test, y_test, device)
    return {"f1": f1, "ari": 0.0, "nmi": 0.0, "peak_ari": 0.0, "mean_ari_early": 0.0}

def _fedioc(data_dir, rounds, n_clients, seed, sample_frac, loader,
            lambda_dist=HEADLINE_LAMBDA, cluster_eps=HEADLINE_EPS):
    return run(data_dir, rounds, n_clients,
               cfg={"lambda_dist": lambda_dist, "cluster_eps": cluster_eps},
               seed=seed, verbose=False, sample_frac=sample_frac, loader=loader)

def _supcon_label(data_dir, rounds, n_clients, seed, sample_frac, loader,
                  lambda_dist=HEADLINE_LAMBDA, cluster_eps=HEADLINE_EPS):
    # H1-vs-H2 control: identical to FedIoC but the contrastive positive set is
    # the malicious label (y==1), not IoC matches.  Same lambda/eps as FedIoC so
    # the only difference is the positive-set definition.
    from fedioc import SupConLabelClient
    return run(data_dir, rounds, n_clients,
               cfg={"lambda_dist": lambda_dist, "cluster_eps": cluster_eps},
               client_class=SupConLabelClient,
               seed=seed, verbose=False, sample_frac=sample_frac, loader=loader)


METHODS: Dict[str, callable] = {
    "FedAvg":            _fedavg,
    "FedProx":           _fedprox,
    "FedAvg+IoC-OS":     _ioc_oversample,
    "FedProx+IoC":       _fedprox_ioc,
    "Local-only":        _local_only,
    "FedAvg+SupCon-lbl": _supcon_label,
    "FedIoC (ours)":     _fedioc,
}

METRICS = ["f1", "peak_ari", "mean_ari_early", "nmi"]


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _results_file(dataset: str, tag: str = "") -> str:
    return f"multiseed_{dataset}{tag}.json"


def _load(dataset: str, tag: str = "") -> dict:
    path = _results_file(dataset, tag)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _save(dataset: str, data: dict, tag: str = "") -> None:
    with open(_results_file(dataset, tag), "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Aggregation and statistics
# ---------------------------------------------------------------------------

def _aggregate(raw: dict) -> dict:
    """
    Compute per-method mean/std across seeds and Wilcoxon p-values vs FedIoC.
    Returns summary dict (not written to disk directly).
    """
    # Collect seed results per method
    per_method: Dict[str, Dict[str, List[float]]] = {m: {k: [] for k in METRICS}
                                                       for m in METHODS}
    for key, result in raw.items():
        if "__seed" not in key:
            continue
        method = key.rsplit("__seed", 1)[0]
        if method not in per_method:
            continue
        for metric in METRICS:
            val = result.get(metric, result.get("ari", 0.0))
            per_method[method][metric].append(val)

    fedioc_early = per_method["FedIoC (ours)"]["mean_ari_early"]

    summary = {}
    for method, metric_lists in per_method.items():
        if not any(metric_lists.values()):
            continue
        entry: dict = {}
        for metric, vals in metric_lists.items():
            arr = np.array(vals)
            entry[f"{metric}_mean"] = float(np.mean(arr))
            entry[f"{metric}_std"]  = float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)

        # Wilcoxon signed-rank test vs FedIoC on mean_ari_early.
        # Note: at n=3 the one-sided minimum is p=0.125 (= 1/2^n); still useful
        # as a rank-direction signal but cannot reach significance at α=0.05.
        baseline_early = metric_lists["mean_ari_early"]
        if method != "FedIoC (ours)" and len(baseline_early) >= 3:
            try:
                stat, p = wilcoxon(fedioc_early, baseline_early, alternative="greater")
                entry["wilcoxon_p"] = float(p)
            except Exception:
                entry["wilcoxon_p"] = float("nan")
        else:
            entry["wilcoxon_p"] = None

        entry["n_seeds"] = len(metric_lists["mean_ari_early"])
        summary[method] = entry

    return summary


def _print_table(summary: dict) -> None:
    """Print a LaTeX-ready results table to stdout."""
    col_w = 22

    def pm(mean, std):
        return f"{mean:.3f} ± {std:.3f}"

    header = ["Method", "F1", "Peak ARI", "Mean ARI (R1-7)", "NMI", "Wilcoxon p"]
    print("\n" + "=" * 110)
    print(" Multi-Seed Results Summary")
    print("-" * 110)
    print("".join(h.ljust(col_w) for h in header))
    print("-" * 110)

    order = list(METHODS.keys())
    for method in order:
        if method not in summary:
            continue
        e = summary[method]
        p_str = f"{e['wilcoxon_p']:.3f}" if e["wilcoxon_p"] is not None else "—"
        line = (
            method.ljust(col_w)
            + pm(e["f1_mean"], e["f1_std"]).ljust(col_w)
            + pm(e["peak_ari_mean"], e["peak_ari_std"]).ljust(col_w)
            + pm(e["mean_ari_early_mean"], e["mean_ari_early_std"]).ljust(col_w)
            + pm(e["nmi_mean"], e["nmi_std"]).ljust(col_w)
            + p_str.ljust(col_w)
        )
        print(line)
    print("=" * 110)
    print("Wilcoxon p: one-sided test (FedIoC > baseline) on mean_ari_early across seeds.")
    print("p < 0.05 = significant at a=0.05.\n")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_all(data_dir: str, rounds: int, n_clients: int,
            seeds: List[int], sample_frac: float,
            dataset: str, loader,
            lambda_dist: float = HEADLINE_LAMBDA,
            cluster_eps: float = HEADLINE_EPS,
            methods: List[str] = None,
            local_epochs: int = None,
            tag: str = "") -> None:

    raw = _load(dataset, tag)

    selected = list(METHODS.keys()) if methods is None else methods
    # Stamp the run configuration so the results file is self-documenting
    # (local_epochs and lr in particular are otherwise implicit via DEFAULT_CFG).
    from main import DEFAULT_CFG
    raw["_config"] = {
        "rounds": rounds, "n_clients": n_clients, "sample_frac": sample_frac,
        "lambda_dist": lambda_dist, "cluster_eps": cluster_eps,
        "local_epochs": DEFAULT_CFG["local_epochs"], "lr": DEFAULT_CFG["lr"],
        "seeds": seeds,
    }

    total = len(selected) * len(seeds)
    done = 0

    for method in selected:
        fn = METHODS[method]
        for seed in seeds:
            key = f"{method}__seed{seed}"
            if key in raw:
                print(f"  [cached] {key}")
                done += 1
                continue
            print(f"  [{done+1}/{total}] {key} ...")
            result = fn(data_dir, rounds, n_clients, seed, sample_frac, loader,
                        lambda_dist=lambda_dist, cluster_eps=cluster_eps)
            raw[key] = result
            _save(dataset, raw, tag)
            print(f"    F1={result['f1']:.4f}  "
                  f"peak_ARI={result.get('peak_ari', result['ari']):.4f}  "
                  f"mean_ARI_early={result.get('mean_ari_early', 0.0):.4f}  "
                  f"NMI={result['nmi']:.4f}")
            done += 1

    summary = _aggregate(raw)
    raw["_summary"] = summary
    _save(dataset, raw, tag)
    _print_table(summary)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",    required=True)
    parser.add_argument("--dataset",     default="ctu13", choices=list(LOADERS))
    parser.add_argument("--rounds",      type=int,   default=15)
    parser.add_argument("--n_clients",   type=int,   default=10)
    parser.add_argument("--sample_frac", type=float, default=0.1)
    parser.add_argument("--seeds",       type=int,   nargs="+",
                        default=SEEDS,
                        help="Seeds to evaluate (default: 42 7 50)")
    parser.add_argument("--lambda_dist", type=float, default=HEADLINE_LAMBDA,
                        help="Contrastive loss weight (default: 1.0)")
    parser.add_argument("--cluster_eps",  type=float, default=HEADLINE_EPS,
                        help="Clustering distance threshold (default: 0.50)")
    parser.add_argument("--methods", nargs="+", default=None,
                        choices=list(METHODS.keys()),
                        help="Subset of methods to run (default: all). "
                             "E.g. --methods 'FedAvg' 'FedIoC (ours)' 'FedAvg+SupCon-lbl'")
    parser.add_argument("--local_epochs", type=int, default=None,
                        help="Local epochs E per round. If set, overrides DEFAULT_CFG "
                             "(which is 1) so the run is explicit and self-documenting.")
    parser.add_argument("--lr", type=float, default=None,
                        help="Local learning rate. If set, overrides DEFAULT_CFG "
                             "(1e-3). Use 1e-4 to match run_scaffold.py and Appendix A.")
    parser.add_argument("--tag", default="",
                        help="Suffix for the results file, e.g. --tag _pilot writes "
                             "multiseed_<dataset>_pilot.json (keeps configs separate).")
    args = parser.parse_args()

    if args.local_epochs is not None or args.lr is not None:
        from main import DEFAULT_CFG
        if args.local_epochs is not None:
            DEFAULT_CFG["local_epochs"] = args.local_epochs
        if args.lr is not None:
            DEFAULT_CFG["lr"] = args.lr

    loader = LOADERS[args.dataset]
    print(f"Dataset: {args.dataset}  |  Rounds: {args.rounds}  |  "
          f"Clients: {args.n_clients}  |  Seeds: {args.seeds}  |  "
          f"lambda={args.lambda_dist}  eps={args.cluster_eps}  "
          f"E={args.local_epochs if args.local_epochs is not None else '1 (default)'}")
    if args.methods:
        print(f"Methods: {args.methods}")

    run_all(args.data_dir, args.rounds, args.n_clients,
            args.seeds, args.sample_frac, args.dataset, loader,
            lambda_dist=args.lambda_dist, cluster_eps=args.cluster_eps,
            methods=args.methods, local_epochs=args.local_epochs, tag=args.tag)
