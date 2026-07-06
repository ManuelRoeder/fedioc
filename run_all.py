"""
Cluster orchestration: run every experiment that backs the WAFL paper at the
new headline configuration (STIX-weighted SupCon; lambda=1.0, tau=0.1,
eps=0.50, alpha=0).

Three suites in fixed order. Each is independently resumable via its own JSON
cache, so interruption is safe:

  1. multiseed       - main comparison table (Table B.1 in paper)
                       6 methods x 3 seeds = 18 runs
  2. sensitivity     - appendix figure: lambda, tau, eps, alpha one-at-a-time
                       (5+3+3+3) x 3 seeds = 42 runs
  3. independent_ioc - Appendix B.3 label-leakage check
                       3 methods x 3 seeds = 9 runs

Total: ~69 runs at sample_frac=0.1, 15 rounds, 10 clients.

Usage on the cluster (single GPU, single node):
    python run_all.py --data_dir /path/to/CTU-13-Dataset

Override any default the same way you would for the underlying scripts:
    python run_all.py --data_dir /data/ctu13 --sample_frac 1.0 --rounds 15
    python run_all.py --data_dir /data/ctu13 --skip sensitivity   # only 1 + 3
    python run_all.py --data_dir /data/ctu13 --only multiseed     # only 1
"""

import argparse
import sys
import time
from typing import List

from main import LOADERS

# Suite entry points
import run_multiseed
import run_sensitivity
import run_independent_ioc


SUITES = ["multiseed", "sensitivity", "independent_ioc"]


def _hms(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


def main(argv: List[str] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir",    required=True,
                   help="Path to dataset directory (e.g. /data/CTU-13-Dataset).")
    p.add_argument("--dataset",     default="ctu13", choices=list(LOADERS))
    p.add_argument("--rounds",      type=int,   default=15)
    p.add_argument("--n_clients",   type=int,   default=10)
    p.add_argument("--sample_frac", type=float, default=0.1,
                   help="Fraction of each scenario to load (paper default 0.1).")
    p.add_argument("--seeds",       type=int,   nargs="+",
                   default=[42, 7, 50],
                   help="Seeds shared across all suites (default: 42 7 50).")
    p.add_argument("--only", nargs="+", choices=SUITES, default=None,
                   help="Run only the listed suite(s).")
    p.add_argument("--skip", nargs="+", choices=SUITES, default=[],
                   help="Skip the listed suite(s).")
    p.add_argument("--lambda_dist", type=float, default=None,
                   help="Override contrastive loss weight for multiseed/independent_ioc.")
    p.add_argument("--cluster_eps",  type=float, default=None,
                   help="Override clustering threshold for multiseed/independent_ioc.")
    args = p.parse_args(argv)

    selected = args.only if args.only else SUITES
    selected = [s for s in selected if s not in args.skip]

    loader = LOADERS[args.dataset]

    # Fall back to each script's own defaults when not specified
    lambda_dist = args.lambda_dist if args.lambda_dist is not None else run_multiseed.HEADLINE_LAMBDA
    cluster_eps  = args.cluster_eps  if args.cluster_eps  is not None else run_multiseed.HEADLINE_EPS

    print("=" * 78)
    print(" FedIoC — full evaluation at headline config (STIX-weighted SupCon)")
    print("-" * 78)
    print(f"  data_dir    : {args.data_dir}")
    print(f"  dataset     : {args.dataset}")
    print(f"  rounds      : {args.rounds}")
    print(f"  n_clients   : {args.n_clients}")
    print(f"  sample_frac : {args.sample_frac}")
    print(f"  seeds       : {args.seeds}")
    print(f"  suites      : {selected}")
    print(f"  lambda_dist : {lambda_dist}")
    print(f"  cluster_eps  : {cluster_eps}")
    print("=" * 78)

    suite_times = {}
    for suite in selected:
        t0 = time.time()
        print(f"\n>>> [{suite}] starting ...")
        try:
            if suite == "multiseed":
                run_multiseed.run_all(
                    args.data_dir, args.rounds, args.n_clients,
                    args.seeds, args.sample_frac, args.dataset, loader,
                    lambda_dist=lambda_dist, cluster_eps=cluster_eps,
                )
            elif suite == "sensitivity":
                run_sensitivity.run_all(
                    args.data_dir, args.rounds, args.n_clients,
                    args.seeds, args.sample_frac, args.dataset, loader,
                )
            elif suite == "independent_ioc":
                run_independent_ioc.run_all(
                    args.data_dir, args.rounds, args.n_clients,
                    args.seeds, args.sample_frac, args.dataset, loader,
                    lambda_dist=lambda_dist, cluster_eps=cluster_eps,
                )
        except KeyboardInterrupt:
            print(f"\n!!! [{suite}] interrupted; cache preserved — resume by re-running.")
            return 130
        suite_times[suite] = time.time() - t0
        print(f">>> [{suite}] done in {_hms(suite_times[suite])}")

    print("\n" + "=" * 78)
    print(" Wall-clock per suite")
    print("-" * 78)
    for suite, secs in suite_times.items():
        print(f"  {suite:<18} {_hms(secs)}")
    print(f"  {'total':<18} {_hms(sum(suite_times.values()))}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
