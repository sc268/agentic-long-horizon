#!/usr/bin/env bash
set -euo pipefail

CONDA_BIN="/home/ubuntu/src/demo/gtc/.miniconda/_conda"
TARGET_ENV="/home/ubuntu/src/agentflow/.conda/envs/agentflow-repro"
SOURCE_ENV="/home/ubuntu/src/agentic-RL/.conda/envs/agentic-rl-m1"

if [[ -d "$TARGET_ENV" ]]; then
  echo "Removing existing env at $TARGET_ENV"
  rm -rf "$TARGET_ENV"
fi

echo "Cloning base env..."
CONDA_NO_PLUGINS=true "$CONDA_BIN" create -y --solver classic -p "$TARGET_ENV" --clone "$SOURCE_ENV"

echo "Installing training dependencies..."
"$TARGET_ENV/bin/python" -m pip install \
  peft==0.18.1 \
  trl==0.28.0 \
  nemo-run==0.7.0 \
  nemo-toolkit==2.6.2 \
  lightning==2.6.1 \
  megatron-core==0.15.3 \
  numpy==1.26.4 \
  setuptools==80.9.0 \
  opencv-python-headless==4.10.0.84

"$TARGET_ENV/bin/python" -m pip uninstall -y vllm mlflow nemo-rl >/dev/null 2>&1 || true
"$TARGET_ENV/bin/python" -m pip check

echo "Environment ready: $TARGET_ENV"
