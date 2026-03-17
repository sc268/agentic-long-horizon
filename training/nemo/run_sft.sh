#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-training/nemo/sft_lora.yaml}"
TRAIN_FILE="${2:-data/datasets/sft_traces_train.jsonl}"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/src/agentflow/.conda/envs/agentflow-repro/bin/python}"

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Config not found: $CONFIG_PATH" >&2
  exit 1
fi

if [[ ! -f "$TRAIN_FILE" ]]; then
  echo "Train dataset not found: $TRAIN_FILE" >&2
  exit 1
fi

echo "Running NeMo SFT with config=$CONFIG_PATH train_file=$TRAIN_FILE"
echo "Adjust command for your NeMo version/environment if needed."

"$PYTHON_BIN" -m nemo_run llm.train \
  --config "$CONFIG_PATH" \
  data.train_ds.file_path="$TRAIN_FILE" \
  trainer.devices=4
