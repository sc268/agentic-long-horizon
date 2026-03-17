#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${BASE_MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
PLANNER_ADAPTER="${PLANNER_ADAPTER:-artifacts/checkpoints/dpo_lora}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8001}"

echo "Starting vLLM model server on ${HOST}:${PORT}"
echo "BASE_MODEL=${BASE_MODEL}"
echo "PLANNER_ADAPTER=${PLANNER_ADAPTER}"

vllm serve "$BASE_MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --enable-lora \
  --lora-modules planner="$PLANNER_ADAPTER"
