"""
Independent IoC source experiment - Appendix B.3.

For each client the local partition is split 70/30 by row order (temporal):
  - Training set : first 70 % -- model gradient updates
  - IoC source   : held-out 30 % -- indicators extracted here only

Bidirectional matching (SrcAddr + DstAddr) maximises IoC-matched training
flows when the hold-out covers different infrastructure IPs than the training
portion.  This directly tests whether gradient alignment is driven by campaign-
specific IoC geometry or by label-leakage (IoC ~ botnet class labels in the
standard setup).

Three methods compared across 5 seeds:
  FedAvg           -- no IoC, standard FedAvg baseline
  FedIoC (std)     -- IoC from the full partition (standard setup)
  FedIoC (indep)   -- IoC from the held-out 30 % (independent setup)

Usage:
    python run_independent_ioc.py --data_dir /data/CTU-13-Dataset
    python run_independent_ioc.py --data_dir /data/CTU-13-Dataset --dataset ctu13 --rounds 15 --sample_frac 0.1
"""

import argparse
import json
import os
from typing import List

import numpy as np
import torch

from data import extract_ioc, extract_ioc_mask, featurize
from fedioc import FedIoCClient
from main import LOADERS, run

SEEDS   = [42, 7, 50]   # 3-seed headline run with STIX-weighted contrastive loss
METRICS = ["f1", "peak_ari", "mean_ari_early", "nmi"]

# Headline config — overridable via run_all() args or --lambda_dist / --cluster_eps CLI
HEADLINE_LAMBDA = 1.0
HEADLINE_EPS    = 0.50


# ---------------------------------------------------------------------------
# Independent-IoC client
# ---------------------------------------------------------------------------

class IndepIoCClient(FedIoCClient):
    """
    FedIoC client with a temporally independent IoC source (Appendix B.3).

    The client partition is split 70/30 by row order:
      - Training set  : first 70 %  (model gradient updates)
      - IoC source    : held-out 30 % (indicator extraction only)

    Bidirectional matching (SrcAddr + DstAddr) maximises IoC-matched training
    flows, compensating for reduced IP overlap between the two halves.

    local_train is inherited unchanged from FedIoCClient.
    """

    def __init__(self, client_id: int, df, scaler,
                 device: torch.device, cfg: dict):
        # Bypass FedIoCClient.__init__; set the same attributes it expects.
        self.id     = client_id
        self.df     = df
        self.scaler = scaler
        self.device = device
        self.cfg    = cfg

        if len(df) == 0:
            self.X = torch.zeros(0, 5, device=device)
            self.y = torch.zeros(0, dtype=torch.long, device=device)
            self.class_weights = torch.ones(2, dtype=torch.float32, device=device)
            self._iocs = []
            self.ioc_mask = torch.zeros(0, dtype=torch.bool, device=device)
            self._df = df.reset_index(drop=True)
            self._bidirectional = True
            return

        # 70/30 temporal split — fall back to full df if partition is too small
        # to split (< 10 rows total after sample_frac subsampling).
        MIN_SPLIT_ROWS = 10
        if len(df) >= MIN_SPLIT_ROWS:
            split    = int(len(df) * 0.70)
            df_train = df.iloc[:split].reset_index(drop=True)
            df_ioc   = df.iloc[split:].reset_index(drop=True)
        else:
            df_train = df.reset_index(drop=True)
            df_ioc   = df.iloc[0:0]          # empty — no IoC source available

        # featurize training partition (may be full df when partition too small)
        X, y, _ = featurize(df_train, scaler)
        self.X = torch.tensor(X, device=device)
        self.y = torch.tensor(y, device=device)

        counts = np.bincount(y, minlength=2).astype(float)
        counts = np.where(counts == 0, 1.0, counts)
        self.class_weights = torch.tensor(
            counts.sum() / (2 * counts), dtype=torch.float32, device=device
        )

        # IoC from held-out 30 %, bidirectional (SrcAddr + DstAddr)
        self._iocs    = extract_ioc(df_ioc, include_dst=True) if len(df_ioc) > 0 else []
        raw_mask      = extract_ioc_mask(df_train, self._iocs, bidirectional=True)
        self.ioc_mask = torch.tensor(raw_mask, dtype=torch.bool, device=device)
        # _df aligns row-for-row with self.X for round-dependent STIX weighting
        # in the inherited local_train (uses extract_ioc_weights via _df).
        self._df            = df_train
        self._bidirectional = True

        n_ioc   = int(self.ioc_mask.sum())
        n_train = len(y)
        n_src   = int(np.sum(extract_ioc_mask(df_train, self._iocs, bidirectional=False)))
        fallback = " [fallback: no split]" if len(df) < MIN_SPLIT_ROWS else ""
        print(
            f"    [indep-ioc {client_id:2d}] "
            f"train={n_train:,}  "
            f"ioc_matched={n_ioc:,} ({100*n_ioc/max(n_train,1):.1f}%)  "
            f"src_only={n_src:,}  "
            f"indicators={len(self._iocs)}{fallback}"
        )


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _results_file(dataset: str) -> str:
    return f"independent_ioc_{dataset}.json"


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
# Method registry
# ---------------------------------------------------------------------------

def _run_fedavg(data_dir, rounds, n_clients, sample_frac, loader, seed,
                lambda_dist=HEADLINE_LAMBDA, cluster_eps=HEADLINE_EPS):
    return run(data_dir, rounds, n_clients,
               cfg={"lambda_dist": 0.0, "cluster_eps": cluster_eps}, ioc_coverage=0.0,
               seed=seed, verbose=False, sample_frac=sample_frac, loader=loader)


def _run_fedioc_std(data_dir, rounds, n_clients, sample_frac, loader, seed,
                    lambda_dist=HEADLINE_LAMBDA, cluster_eps=HEADLINE_EPS):
    return run(data_dir, rounds, n_clients,
               cfg={"lambda_dist": lambda_dist, "cluster_eps": cluster_eps},
               seed=seed, verbose=False, sample_frac=sample_frac, loader=loader)


def _run_fedioc_indep(data_dir, rounds, n_clients, sample_frac, loader, seed,
                      lambda_dist=HEADLINE_LAMBDA, cluster_eps=HEADLINE_EPS):
    return run(data_dir, rounds, n_clients,
               cfg={"lambda_dist": lambda_dist, "cluster_eps": cluster_eps},
               client_class=IndepIoCClient,
               seed=seed, verbose=False, sample_frac=sample_frac, loader=loader)


METHODS = {
    "FedAvg":         _run_fedavg,
    "FedIoC (std)":   _run_fedioc_std,
    "FedIoC (indep)": _run_fedioc_indep,
}


# ---------------------------------------------------------------------------
# Main sweep
# ---------------------------------------------------------------------------

def run_all(data_dir: str, rounds: int, n_clients: int,
            seeds: List[int], sample_frac: float,
            dataset: str, loader,
            lambda_dist: float = HEADLINE_LAMBDA,
            cluster_eps: float = HEADLINE_EPS) -> None:

    raw = _load(dataset)

    for method, fn in METHODS.items():
        for seed in seeds:
            key = f"{method}__seed{seed}"
            if key in raw:
                print(f"  [cached] {key}")
                continue
            print(f"  Running {key} ...")
            r = fn(data_dir, rounds, n_clients, sample_frac, loader, seed,
                   lambda_dist=lambda_dist, cluster_eps=cluster_eps)
            raw[key] = {**r, "method": method, "seed": seed}
            _save(dataset, raw)
            print(
                f"    peak_ARI={r.get('peak_ari', r['ari']):.4f}  "
                f"mean_ARI_early={r.get('mean_ari_early', 0.0):.4f}  "
                f"F1={r['f1']:.4f}"
            )

    # Build summary
    summary = {}
    for method in METHODS:
        per_metric: dict = {m: [] for m in METRICS}
        for seed in seeds:
            key = f"{method}__seed{seed}"
            if key not in raw:
                continue
            for m in METRICS:
                per_metric[m].append(raw[key].get(m, raw[key].get("ari", 0.0)))
        summary[method] = {}
        for m, vals in per_metric.items():
            arr = np.array(vals)
            summary[method][f"{m}_mean"] = float(np.mean(arr)) if arr.size else 0.0
            summary[method][f"{m}_std"]  = (
                float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            )

    raw["_summary"] = summary
    _save(dataset, raw)

    print(f"\n{'Method':<20} {'Peak ARI':>10} {'+-SD':>6} {'Mean ARI(1-7)':>14} {'+-SD':>6} {'F1':>7}")
    print("-" * 68)
    for method in METHODS:
        s = summary.get(method, {})
        print(
            f"{method:<20} "
            f"{s.get('peak_ari_mean', 0):>10.4f} "
            f"{s.get('peak_ari_std',  0):>6.3f} "
            f"{s.get('mean_ari_early_mean', 0):>14.4f} "
            f"{s.get('mean_ari_early_std',  0):>6.3f} "
            f"{s.get('f1_mean', 0):>7.4f}"
        )
    print(f"\nResults saved to {_results_file(dataset)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",    required=True)
    parser.add_argument("--dataset",     default="ctu13", choices=list(LOADERS))
    parser.add_argument("--rounds",      type=int,   default=15)
    parser.add_argument("--n_clients",   type=int,   default=10)
    parser.add_argument("--sample_frac", type=float, default=0.1)
    parser.add_argument("--seeds",       type=int,   nargs="+", default=SEEDS)
    parser.add_argument("--lambda_dist", type=float, default=HEADLINE_LAMBDA,
                        help="Contrastive loss weight (default: 1.0)")
    parser.add_argument("--cluster_eps",  type=float, default=HEADLINE_EPS,
                        help="Clustering distance threshold (default: 0.50)")
    args = parser.parse_args()

    loader = LOADERS[args.dataset]
    print(
        f"Dataset: {args.dataset}  |  Rounds: {args.rounds}  |  "
        f"Clients: {args.n_clients}  |  Seeds: {args.seeds}  |  "
        f"lambda={args.lambda_dist}  eps={args.cluster_eps}"
    )
    run_all(args.data_dir, args.rounds, args.n_clients,
            args.seeds, args.sample_frac, args.dataset, loader,
            lambda_dist=args.lambda_dist, cluster_eps=args.cluster_eps)
