"""Capture per-round gradient cosine matrices for visualization.

Runs FedAvg, FedProx, and FedIoC at the headline config (seed=42,
sample_frac=0.1, 15 rounds, lambda=1.0, eps=0.50) and saves per-round
(S_matrix, cluster_labels) plus the ground-truth campaign assignment to
results/capture_seed42_ctu13.npz.

This does NOT change fedioc.py or main.py; it monkey-patches FedIoCServer
in-process so the production pipeline stays untouched.
"""
import sys
import numpy as np
import torch
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
RESULTS = CODE.parent / "results"
RESULTS.mkdir(exist_ok=True)
DATA_DIR = str(CODE.parent / "data" / "CTU-13-Dataset")

# ---------------------------------------------------------------------------
# Monkey-patch FedIoCServer to capture S + labels per round
# ---------------------------------------------------------------------------
import fedioc
import main

ORIGINAL_SERVER = fedioc.FedIoCServer
CAPTURE = []   # list of dicts: {"round": t, "S": ..., "labels": ...}


class CapturingFedIoCServer(ORIGINAL_SERVER):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._round = 0

    def step(self, gradients):
        self._round += 1
        G = torch.stack(gradients).cpu().numpy().astype(np.float64)
        norms = np.linalg.norm(G, axis=1, keepdims=True) + 1e-9
        Gn = G / norms
        S = Gn @ Gn.T
        clusters, new_weights = super().step(gradients)
        CAPTURE.append({"round": self._round,
                         "S": S.copy(),
                         "labels": np.asarray(clusters).copy()})
        return clusters, new_weights


fedioc.FedIoCServer = CapturingFedIoCServer
main.FedIoCServer = CapturingFedIoCServer

# ---------------------------------------------------------------------------
# Helpers from main + per-method runners (mirror run_multiseed.py settings)
# ---------------------------------------------------------------------------
from main import run, _build_data
from data import load_ctu13, dominant_campaign

HEADLINE_LAMBDA = 1.0
HEADLINE_EPS    = 0.50
SEED            = 42
SAMPLE_FRAC     = 0.1
ROUNDS          = 15
N_CLIENTS       = 10


def run_method(name, cfg_overrides, client_class=None):
    """Run one method, return list of per-round captures."""
    global CAPTURE
    CAPTURE = []
    print(f"[capture] {name} ...", flush=True)
    result = run(DATA_DIR, ROUNDS, N_CLIENTS,
                 cfg=cfg_overrides,
                 seed=SEED, verbose=True, sample_frac=SAMPLE_FRAC,
                 loader=load_ctu13, client_class=client_class)
    print(f"  -> peak_ari={result['peak_ari']:.3f}  "
          f"mean_ari_early={result['mean_ari_early']:.3f}  "
          f"f1={result['f1']:.3f}")
    return list(CAPTURE), result["ari_history"]


def main_capture():
    # True labels are deterministic from (data_dir, n_clients, seed, sample_frac)
    _, _, _, _, true_labels = _build_data(DATA_DIR, N_CLIENTS, SEED,
                                            sample_frac=SAMPLE_FRAC,
                                            loader=load_ctu13)
    print(f"[capture] true_labels: {true_labels.tolist()}")

    runs = {}

    cap, hist = run_method(
        "FedAvg",
        {"lambda_dist": 0.0, "cluster_eps": HEADLINE_EPS},
    )
    runs["FedAvg"] = (cap, hist)

    from fedioc import FedProxClient
    cap, hist = run_method(
        "FedProx",
        {"fedprox_mu": 0.01, "cluster_eps": HEADLINE_EPS},
        client_class=FedProxClient,
    )
    runs["FedProx"] = (cap, hist)

    cap, hist = run_method(
        "FedIoC",
        {"lambda_dist": HEADLINE_LAMBDA, "cluster_eps": HEADLINE_EPS},
    )
    runs["FedIoC"] = (cap, hist)

    # ---- pack into a single npz ---------------------------------------------
    payload = {"true_labels": true_labels,
               "methods": np.array(list(runs.keys())),
               "rounds": ROUNDS,
               "seed": SEED,
               "sample_frac": SAMPLE_FRAC,
               "eps": HEADLINE_EPS,
               "lambda": HEADLINE_LAMBDA}
    for name, (cap, hist) in runs.items():
        S_stack = np.stack([c["S"] for c in cap])     # (R, N, N)
        L_stack = np.stack([c["labels"] for c in cap])  # (R, N)
        payload[f"{name}_S"] = S_stack
        payload[f"{name}_labels"] = L_stack
        payload[f"{name}_ari_history"] = np.asarray(hist)

    out = RESULTS / "capture_seed42_ctu13.npz"
    np.savez_compressed(out, **payload)
    print(f"[capture] saved -> {out}")

    print("\n[capture] per-round ARI:")
    for name, (_, hist) in runs.items():
        hist_str = ", ".join(f"{h:.2f}" for h in hist)
        print(f"  {name:8s}: [{hist_str}]")


if __name__ == "__main__":
    main_capture()
