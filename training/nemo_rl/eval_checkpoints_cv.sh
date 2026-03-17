#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/src/agentflow/.conda/envs/agentflow-repro/bin/python}"

CHECKPOINT_GLOB="${CHECKPOINT_GLOB:-artifacts/nemo_rl/grpo_ckpts_hf_step*/}"
OUTPUT_ROOT="${OUTPUT_ROOT:-eval_runs/rl_ckpt_cv}"
DATASET_ROOT="${DATASET_ROOT:-data/datasets/cv64_k5}"
WORLD_ROOT="${WORLD_ROOT:-data/synth/worlds_cv64}"
FOLDS="${FOLDS:-0,1,2,3,4}"
GPUS="${GPUS:-0,1,2,3}"
MAX_WORKERS="${MAX_WORKERS:-4}"
LOOP_BREAKER_POLICY="${LOOP_BREAKER_POLICY:-hybrid}"
SUITE="${SUITE:-all}"
MAX_STEPS_PER_TASK="${MAX_STEPS_PER_TASK:-32}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
SEED="${SEED:-42}"
MAX_EVAL="${MAX_EVAL:-0}"
MAX_SAFETY="${MAX_SAFETY:-0}"
MAX_TOOLFAIL="${MAX_TOOLFAIL:-0}"
AS_ADAPTER="${AS_ADAPTER:-0}"
BASE_MODEL="${BASE_MODEL:-google/gemma-3-1b-it}"
REUSE_EXISTING="${REUSE_EXISTING:-1}"
CONVERT_DCP_TO_HF="${CONVERT_DCP_TO_HF:-1}"
CONVERT_PYTHON_BIN="${CONVERT_PYTHON_BIN:-/home/ubuntu/src/demo/gtc/.miniconda/envs/nemo-rl/bin/python}"
CONVERT_SCRIPT="${CONVERT_SCRIPT:-/home/ubuntu/src/demo/gtc/nemo-rl/examples/converters/convert_dcp_to_hf.py}"
PROTOCOL_LOCK="${PROTOCOL_LOCK:-}"

CMD=(
  "$PYTHON_BIN" scripts/eval_rl_checkpoints_cv.py
  --repo-root "$ROOT_DIR"
  --output-root "$OUTPUT_ROOT"
  --dataset-root "$DATASET_ROOT"
  --world-root "$WORLD_ROOT"
  --folds "$FOLDS"
  --gpus "$GPUS"
  --max-workers "$MAX_WORKERS"
  --checkpoint-glob "$CHECKPOINT_GLOB"
  --loop-breaker-policy "$LOOP_BREAKER_POLICY"
  --suite "$SUITE"
  --max-steps-per-task "$MAX_STEPS_PER_TASK"
  --max-new-tokens "$MAX_NEW_TOKENS"
  --seed "$SEED"
  --max-eval "$MAX_EVAL"
  --max-safety "$MAX_SAFETY"
  --max-toolfail "$MAX_TOOLFAIL"
  --base-model "$BASE_MODEL"
  --convert-python-bin "$CONVERT_PYTHON_BIN"
  --convert-script "$CONVERT_SCRIPT"
)

if [[ "$AS_ADAPTER" == "1" ]]; then
  CMD+=(--as-adapter)
fi
if [[ "$REUSE_EXISTING" == "1" ]]; then
  CMD+=(--reuse-existing)
fi
if [[ "$CONVERT_DCP_TO_HF" == "1" ]]; then
  CMD+=(--convert-dcp-to-hf)
fi
if [[ -n "$PROTOCOL_LOCK" ]]; then
  CMD+=(--protocol-lock "$PROTOCOL_LOCK")
fi

echo "Evaluating RL checkpoints via held-out CV"
echo "  checkpoint_glob=$CHECKPOINT_GLOB"
echo "  output_root=$OUTPUT_ROOT"
echo "  folds=$FOLDS gpus=$GPUS workers=$MAX_WORKERS"
echo "  max_eval=$MAX_EVAL max_safety=$MAX_SAFETY max_toolfail=$MAX_TOOLFAIL"

"${CMD[@]}"
