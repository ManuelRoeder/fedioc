#!/usr/bin/env bash
# ===========================================================================
# Consistent Table 1 regeneration for the FedIoC paper, INCLUDING the
# SupCon-label H1-vs-H2 confound control (FedAvg+SupCon-lbl).
#
# Why a regeneration is needed:
#   * E mismatch: the paper text said E=10, but the code default is E=1 and
#     E=10 collapses the gradient-clustering signal (ARI -> ~0.17). The real
#     headline regime is E=1.
#   * lr mismatch: run_multiseed used DEFAULT_CFG lr=1e-3 while run_scaffold
#     (and Appendix A) use lr=1e-4 -- the two halves of Table 1 were not
#     mutually comparable.
#   This script pins ONE config across BOTH runner scripts so every row of
#   Table 1 is comparable, and adds the SupCon-label control.
#
# Pinned config (matches Appendix A, with the E correction):
#   E=1, lr=1e-4, lambda=1.0, eps=0.50 (CTU-13) / 0.07 (UNSW-NB15),
#   rounds=15, sample_frac=0.1, seeds=42,7,50.
#
# Methods covered:
#   run_multiseed -> Local-only, FedAvg, FedProx, FedAvg+IoC-OS, FedProx+IoC,
#                    FedAvg+SupCon-lbl (control), FedIoC (ours)
#   run_scaffold  -> SCAFFOLD (--no_ioc) and SCAFFOLD+IoC
#
# Usage:
#   ./reproduce_table1.sh <CTU-13-Dataset_dir> <unsw-nb15_dir> [gpu_index]
#
# GPU selection (GPU 0 may be busy on the server):
#   * if CUDA_VISIBLE_DEVICES is already exported, it is respected as-is;
#   * else if a 3rd arg is given, that GPU index is used;
#   * else the GPU with the most free memory is auto-selected via nvidia-smi.
#
# Approx cost (per the dev GPU, RTX 3080 laptop): CTU-13 ~22 min / (method,seed)
# at E=1; UNSW-NB15 ~2 min. Full run_multiseed + run_scaffold ~ 9-11 h on that
# GPU; scale to your server. All runners are RESUMABLE (cached seeds skipped),
# so the script is safe to re-launch if interrupted.
# ===========================================================================
set -euo pipefail

CTU_DIR="${1:?usage: reproduce_table1.sh <ctu13_dir> <unsw_dir>}"
UNSW_DIR="${2:?usage: reproduce_table1.sh <ctu13_dir> <unsw_dir>}"

E=1
LR=1e-4
ROUNDS=15
SF=0.1
SEEDS="42 7 50"
TAG="_table1_e1"

# --- GPU selection ---------------------------------------------------------
GPU_ARG="${3:-}"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "GPU: respecting pre-set CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
elif [[ -n "$GPU_ARG" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ARG"
    echo "GPU: using index $GPU_ARG (from argument)"
elif command -v nvidia-smi >/dev/null 2>&1; then
    # Pick the index with the most free memory. awk reads all rows (no head/
    # SIGPIPE) so it is safe under 'set -o pipefail'.
    BEST_GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); if($2+0>max){max=$2+0; idx=$1}} END{print idx}')
    export CUDA_VISIBLE_DEVICES="$BEST_GPU"
    echo "GPU: auto-selected index $BEST_GPU (most free memory)"
    nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader \
        | sed 's/^/      /'
else
    echo "GPU: WARNING -- nvidia-smi not found; leaving selection to PyTorch (cuda:0)."
fi

echo "=== [1/4] run_multiseed: CTU-13 (eps=0.50) ==="
python -u run_multiseed.py --data_dir "$CTU_DIR" --dataset ctu13 \
    --rounds "$ROUNDS" --sample_frac "$SF" --seeds $SEEDS \
    --local_epochs "$E" --lr "$LR" --cluster_eps 0.50 --tag "$TAG"

echo "=== [2/4] run_multiseed: UNSW-NB15 (eps=0.07) ==="
python -u run_multiseed.py --data_dir "$UNSW_DIR" --dataset unswnb15 \
    --rounds "$ROUNDS" --sample_frac "$SF" --seeds $SEEDS \
    --local_epochs "$E" --lr "$LR" --cluster_eps 0.07 --tag "$TAG"

echo "=== [3/4] run_scaffold: SCAFFOLD+IoC, both datasets ==="
python -u run_scaffold.py --ctu13_dir "$CTU_DIR" --unsw_dir "$UNSW_DIR" \
    --local_epochs "$E" --rounds "$ROUNDS" --sample_frac "$SF" --seeds $SEEDS

echo "=== [4/4] run_scaffold: SCAFFOLD (no IoC), both datasets ==="
python -u run_scaffold.py --ctu13_dir "$CTU_DIR" --unsw_dir "$UNSW_DIR" \
    --local_epochs "$E" --rounds "$ROUNDS" --sample_frac "$SF" --seeds $SEEDS --no_ioc

echo
echo "=== DONE. Result files: ==="
echo "  multiseed_ctu13${TAG}.json      multiseed_unswnb15${TAG}.json"
echo "  scaffold_ep${E}_ctu13.json      scaffold_ep${E}_unswnb15.json"
echo "  scaffold_only_ep${E}_ctu13.json scaffold_only_ep${E}_unswnb15.json"
echo "Each multiseed_*.json carries a _config block recording E, lr, eps, lambda, seeds."
