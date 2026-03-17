#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/src/agentflow/.conda/envs/agentflow-repro/bin/python}"
TRAIN_FILE="${TRAIN_FILE:-data/datasets/choice_sft_train.jsonl}"
VAL_FILE="${VAL_FILE:-data/datasets/choice_sft_val.jsonl}"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-google/gemma-3-1b-it}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/checkpoints/choice_sft_lora}"
MAX_STEPS="${MAX_STEPS:--1}"
NUM_EPOCHS="${NUM_EPOCHS:-1.0}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
MAX_LENGTH="${MAX_LENGTH:-1536}"
LR="${LR:-1e-4}"
PRECISION="${PRECISION:-bf16}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
HF_HOME="${HF_HOME:-/home/ubuntu/sculatana/cache/hf}"

if [[ ! -f "$TRAIN_FILE" ]]; then
  echo "Train file not found: $TRAIN_FILE" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES
export HF_HOME
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

echo "Launching distributed choice-only SFT LoRA"
echo "python=$PYTHON_BIN model=$MODEL_NAME_OR_PATH train_file=$TRAIN_FILE val_file=$VAL_FILE output=$OUTPUT_DIR"
echo "gpus=$CUDA_VISIBLE_DEVICES nproc=$NPROC_PER_NODE max_steps=$MAX_STEPS epochs=$NUM_EPOCHS"

CMD=(
  "$PYTHON_BIN" -m torch.distributed.run
  --standalone
  --nproc_per_node="$NPROC_PER_NODE"
  training/hf/run_choice_sft_lora_torchrun.py
  --train-file "$TRAIN_FILE"
  --model-name-or-path "$MODEL_NAME_OR_PATH"
  --output-dir "$OUTPUT_DIR"
  --max-length "$MAX_LENGTH"
  --per-device-batch-size "$PER_DEVICE_BATCH_SIZE"
  --gradient-accumulation-steps "$GRAD_ACCUM"
  --learning-rate "$LR"
  --precision "$PRECISION"
  --gradient-checkpointing
  --local-files-only
  --max-steps "$MAX_STEPS"
  --num-train-epochs "$NUM_EPOCHS"
)

if [[ -f "$VAL_FILE" ]]; then
  CMD+=(--val-file "$VAL_FILE")
fi

"${CMD[@]}"
