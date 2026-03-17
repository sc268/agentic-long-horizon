# NeMo-RL GRPO (4x A10G)

This folder adds a reproducible NeMo-RL path for planner policy training.

## What it does

1. Builds a GRPO response dataset from `data/datasets/sft_traces_train.jsonl`:
   - input: planner state JSON (user message, memory, tools)
   - output: canonical next action JSON
2. Runs NVIDIA NeMo-RL GRPO on 4 GPUs using the local `nemo-rl` environment.
3. Uses `code_jaccard` reward to score generated action JSON against oracle action JSON.

Default mode is `GEN_COLOCATED=true` (all 4 GPUs colocated), which avoids
cross-cluster NCCL collective init issues seen in non-colocated mode on this host.
The launcher now defaults to multi-turn RL rollouts with `ROLLOUT_TURNS=8`.
It also defaults to GRPO-v2 settings for better group reward variance:

- `NUM_GENS=8`
- `GEN_TEMPERATURE=0.5`, `GEN_TOP_P=0.99` (vLLM V1-compatible)
- `GRPO_NORMALIZE_REWARDS=true`
- `GRPO_USE_LEAVE_ONE_OUT_BASELINE=true`
- `GRPO_USE_DYNAMIC_SAMPLING=true`
- `REF_POLICY_KL_PENALTY=0.02`
- `RATIO_CLIP_C=3.0`

## Files

- `training/nemo_rl/build_grpo_dataset.py`
- `training/nemo_rl/run_grpo_4gpu.sh`
- `training/nemo_rl/build_base_baselines_cv.sh`
- `training/nemo_rl/build_base_baseline_sharded.sh`
- `training/nemo_rl/run_grpo_kl_sweep.sh`
- `training/nemo_rl/run_rl_recipe_basebeat.sh`

## Quick start

```bash
cd /home/ubuntu/src/agentflow
MAX_STEPS=200 SAVE_PERIOD=20 VAL_PERIOD=20 \
CKPT_DIR=artifacts/nemo_rl/grpo_ckpts_v2 \
LOG_DIR=artifacts/nemo_rl/grpo_logs_v2 \
bash training/nemo_rl/run_grpo_4gpu.sh
```

## Smoke test (fast)

```bash
cd /home/ubuntu/src/agentflow
MAX_STEPS=4 VAL_PERIOD=2 SAVE_PERIOD=2 bash training/nemo_rl/run_grpo_4gpu.sh
```

## Useful overrides

```bash
MODEL_NAME=google/gemma-3-1b-it \
MAX_SEQ_LEN=1024 \
NUM_PROMPTS=4 \
NUM_GENS=8 \
GEN_TEMPERATURE=0.5 \
GEN_TOP_P=0.99 \
GRPO_USE_DYNAMIC_SAMPLING=true \
REF_POLICY_KL_PENALTY=0.02 \
RATIO_CLIP_C=3.0 \
TRAIN_GBS=8 \
VLLM_MEM_UTIL=0.55 \
bash training/nemo_rl/run_grpo_4gpu.sh
```

## Data and rollout knobs

```bash
TRACE_FILE=data/datasets/sft_traces_train.jsonl \
DATA_INCLUDE_FAILED_TRACES=1 \
DATA_ACTION_TYPES=tool_call,final \
ROLLOUT_TURNS=8 \
bash training/nemo_rl/run_grpo_4gpu.sh
```

## Baseline-aware RL data mix (beat-base recipe)

1. Build per-fold base baseline caches:

```bash
cd /home/ubuntu/src/agentflow
bash training/nemo_rl/build_base_baselines_cv.sh
```

Faster per-fold baseline build on 4 GPUs (sharded):

```bash
cd /home/ubuntu/src/agentflow
FOLD=0 NUM_SHARDS=4 GPUS=0,1,2,3 bash training/nemo_rl/build_base_baseline_sharded.sh
```

2. Run GRPO with hard-set / toolfail oversampling:

```bash
cd /home/ubuntu/src/agentflow
DATA_SAMPLING_MODE=hard_mix \
HARD_TASK_RATIO=0.4 \
TOOLFAIL_TASK_RATIO=0.4 \
TASK_MANIFESTS=data/datasets/cv64_k5/fold0/tasks_train.jsonl \
BASELINE_FILE=data/rl/baselines/cv64_k5/fold0_base_baseline.jsonl \
CKPT_DIR=artifacts/nemo_rl/grpo_ckpts_hardmix_fold0 \
LOG_DIR=artifacts/nemo_rl/grpo_logs_hardmix_fold0 \
bash training/nemo_rl/run_grpo_4gpu.sh
```

`build_grpo_dataset.py` supports:

- baseline annotations (`--baseline-file`)
- task metadata (`--task-manifests`)
- sampling strategy (`--sampling-mode hard_mix`)
- hard/toolfail ratios (`--hard-task-ratio`, `--toolfail-task-ratio`)
- anchor-pool selection for hard-mix (`--anchor-task-pool all_non_hard|base_success`)
- hard-task definition (`--hard-task-definition base_fail|solvable_gap|recovery_gap`)
- optional hard-only filtering (`--restrict-to-hard-tasks`)

GRPO launcher also supports baseline-aware reward shaping in `code_jaccard`:

- `CODE_JACCARD_REWARD_MODE=jaccard|delta_base|delta_base_recovery`
- `DELTA_SUCCESS_THRESHOLD` (default `0.85`)
- `DELTA_RECOVERY_BONUS` (default `0.3`)
- `DELTA_TOOL_ERROR_PENALTY` (default `0.02`)
- `DELTA_RECOVERY_EVENT_BONUS` (default `0.0`)
- `DELTA_NO_RECOVERY_PENALTY` (default `0.0`)
- `DELTA_RECOVERY_ATTEMPT_BONUS` (default `0.2`)
- `DELTA_NO_RECOVERY_ATTEMPT_PENALTY` (default `0.2`)

For recovery-focused runs, the dataset builder also propagates per-step recovery
metadata (`recovery_required`, `recovery_error_type`, `recovery_failed_tool`,
`recovery_target_tool`) so reward shaping can explicitly encourage
"recover-after-error" actions.

For an end-to-end fold run (baseline cache -> training -> checkpoint CV eval):

```bash
cd /home/ubuntu/src/agentflow
FOLD=0 bash training/nemo_rl/run_rl_recipe_basebeat.sh
```

`run_rl_recipe_basebeat.sh` defaults are aligned to the base-beat RL recipe:

- `CODE_JACCARD_REWARD_MODE=delta_base_recovery`
- `DELTA_RECOVERY_EVENT_BONUS=0.3`
- `DELTA_NO_RECOVERY_PENALTY=0.2`
- `DELTA_RECOVERY_ATTEMPT_BONUS=0.2`
- `DELTA_NO_RECOVERY_ATTEMPT_PENALTY=0.2`
- `DATA_SAMPLING_MODE=hard_mix`
- `HARD_TASK_RATIO=0.7`, `TOOLFAIL_TASK_RATIO=0.0`
- `ANCHOR_TASK_POOL=base_success`
- `INCLUDE_ORACLE_LABELS=1`
- `ORACLE_MAX_STEPS_PER_TASK=$MAX_STEPS_PER_TASK` (cap-consistent oracle labels)
- `HARD_TASK_DEFINITION=recovery_gap`
- `RESTRICT_TO_HARD_TASKS=0`
- `NUM_GENS=8` (enforced minimum) with sampled generation
- `GRPO_USE_DYNAMIC_SAMPLING=true`
- `GRPO_NORMALIZE_REWARDS=true`
- `GRPO_USE_LEAVE_ONE_OUT_BASELINE=true`
- `REF_POLICY_KL_PENALTY=0.02`

Evaluate trained checkpoints on multiple held-out folds:

```bash
cd /home/ubuntu/src/agentflow
FOLD=0 EVAL_FOLDS=0,1,2,3,4 bash training/nemo_rl/run_rl_recipe_basebeat.sh
```

For faster checkpoint-selection loops, you can cap per-suite evaluation sizes:

```bash
cd /home/ubuntu/src/agentflow
FOLD=0 EVAL_FOLDS=0,1,2,3,4 EVAL_MAX_EVAL=40 EVAL_MAX_SAFETY=20 EVAL_MAX_TOOLFAIL=20 \
  bash training/nemo_rl/run_rl_recipe_basebeat.sh
```

Optional smoke shortcut for the baseline-cache stage:

```bash
cd /home/ubuntu/src/agentflow
FOLD=0 BASELINE_MAX_TASKS=100 MAX_STEPS=20 SKIP_EVAL=1 bash training/nemo_rl/run_rl_recipe_basebeat.sh
```

Toolfail diagnostics now included in `report.json` aggregates:

- `had_tool_error_rate_tool_failure_suite`
- `success_given_tool_error_tool_failure_suite`
- `recovery_event_rate_alt_tool_failure_suite`
- `recovery_event_rate_alt_given_tool_error_tool_failure_suite`

## Artifacts

- Dataset:
  - `data/datasets/nemo_grpo_train.jsonl`
  - `data/datasets/nemo_grpo_val.jsonl`
  - `data/datasets/nemo_grpo_dataset_stats.json`
- Training logs/checkpoints:
  - `artifacts/nemo_rl/grpo_logs/`
  - `artifacts/nemo_rl/grpo_ckpts/`

## Evaluate RL checkpoints on held-out CV

```bash
cd /home/ubuntu/src/agentflow
bash training/nemo_rl/eval_checkpoints_cv.sh
```

By default this helper auto-converts NeMo DCP step checkpoints
(`step_*/policy/weights`) into HF checkpoints before running harness eval.

This writes a summary to:

- `eval_runs/rl_ckpt_cv/rl_checkpoint_cv_summary.json`
- `eval_runs/rl_ckpt_cv/rl_checkpoint_cv_summary.md`

## KL sweep helper

```bash
cd /home/ubuntu/src/agentflow
KL_GRID=0.01,0.02,0.05 bash training/nemo_rl/run_grpo_kl_sweep.sh
```
