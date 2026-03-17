# Reproducible Training Environment

Primary env path used for training:
- `/home/ubuntu/src/agentflow/.conda/envs/agentflow-repro`

## What is installed

Core training stack (pinned):
- `torch==2.9.0+cu128`
- `transformers==4.57.1`
- `datasets==4.5.0`
- `accelerate==1.12.0`
- `peft==0.18.1`
- `trl==0.28.0`
- `nemo_run==0.7.0`
- `nemo-toolkit==2.6.2`
- `lightning==2.6.1`
- `megatron-core==0.15.3`
- `numpy==1.26.4`

Saved specs:
- `training/environment/requirements-train.txt` (minimal)
- `training/environment/requirements-full.txt` (full freeze)

## Recreate env (same machine baseline)

1. Clone known-good base env (GPU stack):

```bash
CONDA_NO_PLUGINS=true /home/ubuntu/src/demo/gtc/.miniconda/_conda create -y \
  --solver classic \
  -p /home/ubuntu/src/agentflow/.conda/envs/agentflow-repro \
  --clone /home/ubuntu/src/agentic-RL/.conda/envs/agentic-rl-m1
```

2. Install training extras:

```bash
/home/ubuntu/src/agentflow/.conda/envs/agentflow-repro/bin/python -m pip install \
  peft==0.18.1 trl==0.28.0 nemo-run==0.7.0 \
  nemo-toolkit==2.6.2 lightning==2.6.1 megatron-core==0.15.3 \
  numpy==1.26.4 setuptools==80.9.0
```

3. Verify:

```bash
/home/ubuntu/src/agentflow/.conda/envs/agentflow-repro/bin/python - <<'PY'
import torch, transformers, datasets, accelerate, peft, trl, nemo_run
print('ok', torch.__version__)
PY
```

## Notes

- `training/nemo/run_sft.sh` and `training/nemo/run_dpo.sh` default to this env via `PYTHON_BIN`.
- Override at runtime with `PYTHON_BIN=/path/to/python` if needed.
- `mlflow` and `vllm` were removed in this env to keep dependency resolution clean for NeMo + Megatron.
