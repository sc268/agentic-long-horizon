#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_SCRIPT="${RUN_SCRIPT:-$ROOT_DIR/training/nemo_rl/run_grpo_4gpu.sh}"

KL_GRID="${KL_GRID:-0.01,0.02,0.05}"
BASE_CKPT_DIR="${BASE_CKPT_DIR:-$ROOT_DIR/artifacts/nemo_rl/grpo_ckpts_kl_sweep}"
BASE_LOG_DIR="${BASE_LOG_DIR:-$ROOT_DIR/artifacts/nemo_rl/grpo_logs_kl_sweep}"

for beta in $(echo "$KL_GRID" | tr ',' ' '); do
  suffix="$(echo "$beta" | tr '.' 'p')"
  ckpt_dir="${BASE_CKPT_DIR}_b${suffix}"
  log_dir="${BASE_LOG_DIR}_b${suffix}"
  echo "Running KL sweep beta=$beta"
  echo "  ckpt_dir=$ckpt_dir"
  echo "  log_dir=$log_dir"

  REF_POLICY_KL_PENALTY="$beta" \
  CKPT_DIR="$ckpt_dir" \
  LOG_DIR="$log_dir" \
  bash "$RUN_SCRIPT"
done

