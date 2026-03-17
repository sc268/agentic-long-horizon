#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.conda/envs/agentflow-repro/bin/python}"
BUILD_SCRIPT="${BUILD_SCRIPT:-$ROOT_DIR/scripts/build_base_task_baseline.py}"

DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/data/datasets/cv64_k5}"
WORLD_ROOT="${WORLD_ROOT:-$ROOT_DIR/data/synth/worlds_cv64}"
FOLDS="${FOLDS:-0,1,2,3,4}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/data/rl/baselines/cv64_k5}"

BASE_MODEL="${BASE_MODEL:-google/gemma-3-1b-it}"
ADAPTER_PATH="${ADAPTER_PATH:-}"
LOOP_BREAKER_POLICY="${LOOP_BREAKER_POLICY:-hybrid}"
MAX_STEPS_PER_TASK="${MAX_STEPS_PER_TASK:-32}"
ORACLE_MAX_STEPS_PER_TASK="${ORACLE_MAX_STEPS_PER_TASK:-$MAX_STEPS_PER_TASK}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
SEED="${SEED:-42}"
MAX_TASKS="${MAX_TASKS:-0}"
INCLUDE_ORACLE_LABELS="${INCLUDE_ORACLE_LABELS:-1}"

mkdir -p "$OUTPUT_ROOT"

for fold in $(echo "$FOLDS" | tr ',' ' '); do
  tasks="$DATASET_ROOT/fold${fold}/tasks_train.jsonl"
  out="$OUTPUT_ROOT/fold${fold}_base_baseline.jsonl"
  summary="$OUTPUT_ROOT/fold${fold}_base_baseline.summary.json"
  echo "Building base baseline fold=$fold"
  echo "  tasks=$tasks"
  echo "  out=$out"
  EXTRA_ARGS=()
  if [[ "$INCLUDE_ORACLE_LABELS" == "1" ]]; then
    EXTRA_ARGS+=(--include-oracle-labels --oracle-max-steps-per-task "$ORACLE_MAX_STEPS_PER_TASK")
  fi
  "$PYTHON_BIN" "$BUILD_SCRIPT" \
    --tasks "$tasks" \
    --world-root "$WORLD_ROOT" \
    --output "$out" \
    --summary "$summary" \
    --base-model "$BASE_MODEL" \
    --adapter-path "$ADAPTER_PATH" \
    --loop-breaker-policy "$LOOP_BREAKER_POLICY" \
    --max-steps-per-task "$MAX_STEPS_PER_TASK" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --seed "$SEED" \
    --max-tasks "$MAX_TASKS" \
    "${EXTRA_ARGS[@]}"
done
