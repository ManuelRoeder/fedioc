"""
FedIoC — main training loop.

Usage:
    python main.py --data_dir /path/to/ctu13 --rounds 50 --n_clients 10
"""

import argparse

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data import (dominant_campaign, featurize, load_ctu13, load_unswnb15,
                  partition_clients)

LOADERS = {"ctu13": load_ctu13, "unswnb15": load_unswnb15}
from fedioc import (FedIoCClient, FedIoCServer, FedProxClient,
                    FedIoCOversampleClient, FedProxIoCClient)
from model import MLP, flat_params


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_CFG = {
    "batch_size":          256,
    "local_epochs":          1,
    "lr":                  1e-3,
    "server_lr":            1.0,
    "lambda_dist":          0.5,   # contrastive loss weight
    "tau":                  0.1,   # contrastive temperature
    "cluster_eps":           0.50,  # clustering distance threshold
    "ioc_alpha":            0.0,   # STIX staleness decay rate (0 = no decay)
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def evaluate(model, X_test, y_test, device):
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test, device=device)).argmax(1).cpu().numpy()
    return f1_score(y_test, preds, average="macro", zero_division=0)


def cluster_metrics(true_labels, pred_labels):
    mask = true_labels >= 0   # agglomerative assigns all points, no -1 noise
    if mask.sum() < 2:
        return {"ARI": 0.0, "NMI": 0.0}
    t, p = true_labels[mask], pred_labels[mask]
    return {"ARI": adjusted_rand_score(t, p),
            "NMI": normalized_mutual_info_score(t, p)}


def _build_data(data_dir, n_clients, seed, sample_frac=1.0, loader=None):
    """Load dataset, fit scaler, partition clients. Returns reusable components."""
    if loader is None:
        loader = load_ctu13
    df = loader(data_dir, sample_frac=sample_frac)
    idx = np.arange(len(df))
    from sklearn.model_selection import train_test_split
    tr_idx, te_idx = train_test_split(idx, test_size=0.2,
                                      random_state=seed, stratify=df["y"].values)
    df_train, df_test = df.iloc[tr_idx], df.iloc[te_idx]

    # fit scaler on all 5 features (4 numeric + proto) via featurize
    _, _, scaler = featurize(df_train)
    X_test, y_test, _ = featurize(df_test, scaler)

    client_dfs = partition_clients(df_train, n_clients=n_clients, seed=seed)
    true_labels = np.array([dominant_campaign(cdf) for cdf in client_dfs])

    return client_dfs, scaler, X_test, y_test, true_labels


# ---------------------------------------------------------------------------
# Core training loop (importable by ablation.py)
# ---------------------------------------------------------------------------

EARLY_WINDOW = 7   # rounds 1-N used for peak/mean ARI reporting


def run(data_dir, rounds, n_clients, cfg=None, ioc_coverage=1.0,
        seed=42, verbose=True, sample_frac=1.0, client_class=None, loader=None):
    """
    Train FedIoC (or a variant) and return metrics.

    Args:
        ioc_coverage:  fraction of clients that use IoC each round [0, 1].
        client_class:  FedIoCClient subclass to use (default: FedIoCClient).
    Returns:
        dict with keys: f1, ari, nmi, peak_ari, mean_ari_early
    """
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)          # deterministic model init + dropout

    if client_class is None:
        client_class = FedIoCClient

    client_dfs, scaler, X_test, y_test, true_labels = _build_data(
        data_dir, n_clients, seed, sample_frac=sample_frac, loader=loader
    )
    input_dim = X_test.shape[1]
    global_model = MLP(input_dim).to(device)

    clients = [client_class(i, cdf, scaler, device, cfg)
               for i, cdf in enumerate(client_dfs)]
    server = FedIoCServer(global_model, cfg)

    ari_history = []
    final = {"f1": 0.0, "ari": 0.0, "nmi": 0.0}

    for t in range(1, rounds + 1):
        global_weights = flat_params(global_model).clone()

        ioc_mask = rng.random(n_clients) < ioc_coverage
        gradients = [c.local_train(global_weights, current_round=t,
                                   use_ioc=bool(ioc_mask[i]))
                     for i, c in enumerate(clients)]

        cluster_labels, _ = server.step(gradients)
        cm = cluster_metrics(true_labels, cluster_labels)
        f1 = evaluate(global_model, X_test, y_test, device)
        ari_history.append(cm["ARI"])

        final = {"f1": f1, "ari": cm["ARI"], "nmi": cm["NMI"]}

        if verbose:
            print(f"  Round {t:3d} | F1={f1:.4f} | "
                  f"ARI={cm['ARI']:.4f} | NMI={cm['NMI']:.4f}")

    early = ari_history[:EARLY_WINDOW]
    final["peak_ari"]       = float(max(ari_history))
    final["mean_ari_early"] = float(np.mean(early))
    final["ari_history"]    = [float(v) for v in ari_history]
    return final


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(args):
    loader = LOADERS.get(args.dataset.lower())
    if loader is None:
        raise ValueError(f"Unknown dataset '{args.dataset}'. Choices: {list(LOADERS)}")
    print(f"Loading {args.dataset} from {args.data_dir} ...")
    result = run(
        data_dir=args.data_dir,
        rounds=args.rounds,
        n_clients=args.n_clients,
        sample_frac=args.sample_frac,
        loader=loader,
        verbose=True,
    )
    print(f"\nFinal | F1={result['f1']:.4f} | "
          f"ARI={result['ari']:.4f} | NMI={result['nmi']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",    required=True)
    parser.add_argument("--dataset",     default="ctu13",
                        choices=list(LOADERS),
                        help="Dataset to use (default: ctu13)")
    parser.add_argument("--rounds",      type=int,   default=50)
    parser.add_argument("--n_clients",   type=int,   default=10)
    parser.add_argument("--sample_frac", type=float, default=1.0,
                        help="Fraction of each scenario to load (0.1 = 10%%, fast dev runs)")
    main(parser.parse_args())
