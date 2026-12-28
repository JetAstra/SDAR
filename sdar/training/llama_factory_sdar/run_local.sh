#!/usr/bin/env bash
set -euo pipefail

# Activate the training environment first. Resolve model, data and DeepSpeed
# paths relative to this checkout, regardless of the caller's directory.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE="${WANDB_MODE:-offline}"

config="${1:-examples/train_full_sdar/sdar_4b/sdar_8b_math_cot_full.yaml}"
torchrun \
    --nnodes "${NODE_COUNT:-1}" \
    --node_rank "${NODE_RANK:-0}" \
    --nproc_per_node "${PROC_PER_NODE:-8}" \
    --master_addr "${MASTER_ADDR:-127.0.0.1}" \
    --master_port "${MASTER_PORT:-6000}" \
    ./src/llamafactory/launcher.py \
    "$config"
