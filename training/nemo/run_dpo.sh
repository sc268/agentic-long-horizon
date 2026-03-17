#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-training/nemo/dpo.yaml}"
PREF_FILE="${2:-data/datasets/dpo_pairs_train.jsonl}"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/src/agentflow/.conda/envs/agentflow-repro/bin/python}"

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Config not found: $CONFIG_PATH" >&2
  exit 1
fi

if [[ ! -f "$PREF_FILE" ]]; then
  echo "Preference dataset not found: $PREF_FILE" >&2
  exit 1
fi

echo "Running NeMo DPO with config=$CONFIG_PATH preference_file=$PREF_FILE"
echo "Adjust command for your NeMo aligner version/environment if needed."

"$PYTHON_BIN" -m nemo_run llm.align \
  --config "$CONFIG_PATH" \
  data.preference_ds.file_path="$PREF_FILE" \
  trainer.devices=4
