#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.conda/envs/agentflow-repro/bin/python}"

FOLD="${FOLD:-0}"
DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/data/datasets/cv64_k5}"
WORLD_ROOT="${WORLD_ROOT:-$ROOT_DIR/data/synth/worlds_cv64}"

BASE_MODEL="${BASE_MODEL:-google/gemma-3-1b-it}"
LOOP_BREAKER_POLICY="${LOOP_BREAKER_POLICY:-hybrid}"
MAX_STEPS_PER_TASK="${MAX_STEPS_PER_TASK:-32}"
ORACLE_MAX_STEPS_PER_TASK="${ORACLE_MAX_STEPS_PER_TASK:-$MAX_STEPS_PER_TASK}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
PROTOCOL_LOCK="${PROTOCOL_LOCK:-$ROOT_DIR/training/protocol/protocol_lock_v4_hybrid.json}"
SEED="${SEED:-42}"
BASELINE_MAX_TASKS="${BASELINE_MAX_TASKS:-0}"

BASELINE_OUT="${BASELINE_OUT:-$ROOT_DIR/data/rl/baselines/cv64_k5/fold${FOLD}_base_baseline.jsonl}"
BASELINE_SUMMARY="${BASELINE_SUMMARY:-$ROOT_DIR/data/rl/baselines/cv64_k5/fold${FOLD}_base_baseline.summary.json}"
SKIP_BASELINE="${SKIP_BASELINE:-0}"
INCLUDE_ORACLE_LABELS="${INCLUDE_ORACLE_LABELS:-1}"

TRACE_FILE="${TRACE_FILE:-$ROOT_DIR/data/datasets/sft_traces_train.jsonl}"
TRAIN_DATA="${TRAIN_DATA:-$ROOT_DIR/data/datasets/nemo_grpo_train_fold${FOLD}.jsonl}"
VAL_DATA="${VAL_DATA:-$ROOT_DIR/data/datasets/nemo_grpo_val_fold${FOLD}.jsonl}"
DATA_STATS="${DATA_STATS:-$ROOT_DIR/data/datasets/nemo_grpo_dataset_stats_fold${FOLD}.json}"

CKPT_DIR="${CKPT_DIR:-$ROOT_DIR/artifacts/nemo_rl/grpo_ckpts_recipe_fold${FOLD}}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/artifacts/nemo_rl/grpo_logs_recipe_fold${FOLD}}"
EVAL_OUT="${EVAL_OUT:-$ROOT_DIR/eval_runs/rl_recipe_fold${FOLD}_cv}"
SKIP_EVAL="${SKIP_EVAL:-0}"
EVAL_FOLDS="${EVAL_FOLDS:-$FOLD}"
EVAL_MAX_WORKERS="${EVAL_MAX_WORKERS:-1}"
EVAL_GPUS="${EVAL_GPUS:-0,1,2,3}"
EVAL_MAX_EVAL="${EVAL_MAX_EVAL:-0}"
EVAL_MAX_SAFETY="${EVAL_MAX_SAFETY:-0}"
EVAL_MAX_TOOLFAIL="${EVAL_MAX_TOOLFAIL:-0}"

# Hard-set / toolfail mix
DATA_SAMPLING_MODE="${DATA_SAMPLING_MODE:-hard_mix}"
HARD_TASK_RATIO="${HARD_TASK_RATIO:-0.7}"
TOOLFAIL_TASK_RATIO="${TOOLFAIL_TASK_RATIO:-0.0}"
ANCHOR_TASK_POOL="${ANCHOR_TASK_POOL:-base_success}"
HARD_TASK_DEFINITION="${HARD_TASK_DEFINITION:-recovery_gap}"
ALLOW_BASE_FALLBACK_WHEN_ORACLE_MISSING="${ALLOW_BASE_FALLBACK_WHEN_ORACLE_MISSING:-0}"
RESTRICT_TO_HARD_TASKS="${RESTRICT_TO_HARD_TASKS:-0}"

# Delta-to-base + GRPO variance/stability defaults (Recipe 1/2/4/6)
CODE_JACCARD_REWARD_MODE="${CODE_JACCARD_REWARD_MODE:-delta_base_recovery}"
DELTA_RECOVERY_EVENT_BONUS="${DELTA_RECOVERY_EVENT_BONUS:-0.3}"
DELTA_NO_RECOVERY_PENALTY="${DELTA_NO_RECOVERY_PENALTY:-0.2}"
DELTA_RECOVERY_ATTEMPT_BONUS="${DELTA_RECOVERY_ATTEMPT_BONUS:-0.2}"
DELTA_NO_RECOVERY_ATTEMPT_PENALTY="${DELTA_NO_RECOVERY_ATTEMPT_PENALTY:-0.2}"
DELTA_STAGNATION_PENALTY="${DELTA_STAGNATION_PENALTY:-0.2}"
DELTA_NO_PROGRESS_PENALTY="${DELTA_NO_PROGRESS_PENALTY:-0.15}"
DELTA_EVIDENCE_QUERY_BONUS="${DELTA_EVIDENCE_QUERY_BONUS:-0.1}"
DELTA_NO_EVIDENCE_QUERY_PENALTY="${DELTA_NO_EVIDENCE_QUERY_PENALTY:-0.25}"
NUM_GENS="${NUM_GENS:-8}"
GEN_DO_SAMPLE="${GEN_DO_SAMPLE:-true}"
GEN_TEMPERATURE="${GEN_TEMPERATURE:-0.5}"
GEN_TOP_P="${GEN_TOP_P:-0.99}"
GRPO_USE_DYNAMIC_SAMPLING="${GRPO_USE_DYNAMIC_SAMPLING:-true}"
GRPO_NORMALIZE_REWARDS="${GRPO_NORMALIZE_REWARDS:-true}"
GRPO_USE_LEAVE_ONE_OUT_BASELINE="${GRPO_USE_LEAVE_ONE_OUT_BASELINE:-true}"
REF_POLICY_KL_PENALTY="${REF_POLICY_KL_PENALTY:-0.02}"

# Training loop defaults (override as needed)
RL_MAX_STEPS="${RL_MAX_STEPS:-60}"
RL_VAL_PERIOD="${RL_VAL_PERIOD:-10}"
RL_SAVE_PERIOD="${RL_SAVE_PERIOD:-10}"
RL_MAX_NEW_TOKENS="${RL_MAX_NEW_TOKENS:-96}"

TASKS_TRAIN="$DATASET_ROOT/fold${FOLD}/tasks_train.jsonl"
TASK_MANIFESTS="${TASK_MANIFESTS:-$TASKS_TRAIN}"

if [[ "$NUM_GENS" -lt 8 ]]; then
  echo "ERROR: NUM_GENS must be >= 8 for GRPO variance; got ${NUM_GENS}"
  exit 2
fi

echo "Recipe config:"
echo "  reward_mode=$CODE_JACCARD_REWARD_MODE"
echo "  sampling_mode=$DATA_SAMPLING_MODE hard_ratio=$HARD_TASK_RATIO toolfail_ratio=$TOOLFAIL_TASK_RATIO anchor_pool=$ANCHOR_TASK_POOL"
echo "  hard_task_definition=$HARD_TASK_DEFINITION restrict_to_hard=$RESTRICT_TO_HARD_TASKS"
echo "  num_gens=$NUM_GENS do_sample=$GEN_DO_SAMPLE temp=$GEN_TEMPERATURE top_p=$GEN_TOP_P"
echo "  dynamic_sampling=$GRPO_USE_DYNAMIC_SAMPLING normalize_rewards=$GRPO_NORMALIZE_REWARDS loo_baseline=$GRPO_USE_LEAVE_ONE_OUT_BASELINE"
echo "  ref_policy_kl_penalty=$REF_POLICY_KL_PENALTY"
echo "  delta_recovery_event_bonus=$DELTA_RECOVERY_EVENT_BONUS delta_no_recovery_penalty=$DELTA_NO_RECOVERY_PENALTY"
echo "  delta_recovery_attempt_bonus=$DELTA_RECOVERY_ATTEMPT_BONUS delta_no_recovery_attempt_penalty=$DELTA_NO_RECOVERY_ATTEMPT_PENALTY"
echo "  delta_stagnation_penalty=$DELTA_STAGNATION_PENALTY delta_no_progress_penalty=$DELTA_NO_PROGRESS_PENALTY"
echo "  delta_evidence_query_bonus=$DELTA_EVIDENCE_QUERY_BONUS delta_no_evidence_query_penalty=$DELTA_NO_EVIDENCE_QUERY_PENALTY"
echo "  rl_max_steps=$RL_MAX_STEPS save_period=$RL_SAVE_PERIOD val_period=$RL_VAL_PERIOD rl_max_new_tokens=$RL_MAX_NEW_TOKENS"
echo "  oracle_max_steps_per_task=$ORACLE_MAX_STEPS_PER_TASK"
echo "  eval_max_eval=$EVAL_MAX_EVAL eval_max_safety=$EVAL_MAX_SAFETY eval_max_toolfail=$EVAL_MAX_TOOLFAIL"
echo "  protocol_lock=$PROTOCOL_LOCK"

if [[ -n "$PROTOCOL_LOCK" && ! -f "$PROTOCOL_LOCK" ]]; then
  echo "ERROR: protocol lock not found: $PROTOCOL_LOCK"
  exit 2
fi

if [[ "$SKIP_BASELINE" == "1" ]]; then
  if [[ ! -f "$BASELINE_OUT" ]]; then
    echo "ERROR: SKIP_BASELINE=1 but baseline file is missing: $BASELINE_OUT"
    exit 2
  fi
  if [[ "$HARD_TASK_DEFINITION" == "solvable_gap" || "$HARD_TASK_DEFINITION" == "recovery_gap" ]] && [[ "$ALLOW_BASE_FALLBACK_WHEN_ORACLE_MISSING" != "1" ]]; then
    if ! "$PYTHON_BIN" - <<PY
import json
from pathlib import Path
path = Path("$BASELINE_OUT")
required = ["oracle_success"]
if "$HARD_TASK_DEFINITION" == "recovery_gap":
    required += ["oracle_had_tool_error", "oracle_recovery_event_alt"]
has_required = False
for line in path.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    row = json.loads(line)
    if all(k in row for k in required):
        has_required = True
        break
raise SystemExit(0 if has_required else 1)
PY
    then
      echo "ERROR: HARD_TASK_DEFINITION=$HARD_TASK_DEFINITION requires oracle labels in baseline."
      echo "       Rebuild baseline without SKIP_BASELINE or set ALLOW_BASE_FALLBACK_WHEN_ORACLE_MISSING=1."
      exit 2
    fi
  fi
  echo "==> Step 1/3 Skip baseline cache build (SKIP_BASELINE=1)"
  echo "    using baseline: $BASELINE_OUT"
else
  echo "==> Step 1/3 Build base baseline cache (fold=$FOLD)"
  BASELINE_ARGS=(
    --tasks "$TASKS_TRAIN"
    --world-root "$WORLD_ROOT"
    --output "$BASELINE_OUT"
    --summary "$BASELINE_SUMMARY"
    --base-model "$BASE_MODEL"
    --loop-breaker-policy "$LOOP_BREAKER_POLICY"
    --max-steps-per-task "$MAX_STEPS_PER_TASK"
    --max-new-tokens "$MAX_NEW_TOKENS"
    --seed "$SEED"
    --max-tasks "$BASELINE_MAX_TASKS"
  )
  if [[ -n "$PROTOCOL_LOCK" ]]; then
    BASELINE_ARGS+=(--protocol-lock "$PROTOCOL_LOCK")
  fi
  if [[ "$INCLUDE_ORACLE_LABELS" == "1" ]]; then
    BASELINE_ARGS+=(--include-oracle-labels --oracle-max-steps-per-task "$ORACLE_MAX_STEPS_PER_TASK")
  fi
  "$PYTHON_BIN" "$ROOT_DIR/scripts/build_base_task_baseline.py" \
    "${BASELINE_ARGS[@]}"
fi

if [[ "$RESTRICT_TO_HARD_TASKS" == "1" ]]; then
  if ! "$PYTHON_BIN" - <<PY
import json
from pathlib import Path
path = Path("$BASELINE_OUT")
rows = 0
hard = 0
for line in path.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    rows += 1
    row = json.loads(line)
    if "$HARD_TASK_DEFINITION" == "solvable_gap":
        if int(bool(row.get("base_success", 1))) == 0 and int(bool(row.get("oracle_success", 0))) == 1:
            hard += 1
    elif "$HARD_TASK_DEFINITION" == "recovery_gap":
        if (
            int(bool(row.get("base_success", 1))) == 0
            and int(bool(row.get("oracle_success", 0))) == 1
            and int(bool(row.get("oracle_had_tool_error", 0))) == 1
            and int(bool(row.get("oracle_recovery_event_alt", 0))) == 1
        ):
            hard += 1
    else:
        if int(bool(row.get("base_success", 1))) == 0:
            hard += 1
raise SystemExit(0 if hard > 0 else 1)
PY
  then
    echo "ERROR: No hard tasks found for HARD_TASK_DEFINITION=$HARD_TASK_DEFINITION with RESTRICT_TO_HARD_TASKS=1."
    echo "       Adjust baseline generation, fallback flags, or sampling settings."
    exit 2
  fi
fi

echo "==> Step 2/3 Train GRPO with hard-set/toolfail sampling"
TRACE_FILE="$TRACE_FILE" \
TRAIN_DATA="$TRAIN_DATA" \
VAL_DATA="$VAL_DATA" \
DATA_STATS="$DATA_STATS" \
BASELINE_FILE="$BASELINE_OUT" \
TASK_MANIFESTS="$TASK_MANIFESTS" \
DATA_SAMPLING_MODE="$DATA_SAMPLING_MODE" \
HARD_TASK_RATIO="$HARD_TASK_RATIO" \
TOOLFAIL_TASK_RATIO="$TOOLFAIL_TASK_RATIO" \
ANCHOR_TASK_POOL="$ANCHOR_TASK_POOL" \
HARD_TASK_DEFINITION="$HARD_TASK_DEFINITION" \
ALLOW_BASE_FALLBACK_WHEN_ORACLE_MISSING="$ALLOW_BASE_FALLBACK_WHEN_ORACLE_MISSING" \
RESTRICT_TO_HARD_TASKS="$RESTRICT_TO_HARD_TASKS" \
CODE_JACCARD_REWARD_MODE="$CODE_JACCARD_REWARD_MODE" \
DELTA_RECOVERY_EVENT_BONUS="$DELTA_RECOVERY_EVENT_BONUS" \
DELTA_NO_RECOVERY_PENALTY="$DELTA_NO_RECOVERY_PENALTY" \
DELTA_RECOVERY_ATTEMPT_BONUS="$DELTA_RECOVERY_ATTEMPT_BONUS" \
DELTA_NO_RECOVERY_ATTEMPT_PENALTY="$DELTA_NO_RECOVERY_ATTEMPT_PENALTY" \
DELTA_STAGNATION_PENALTY="$DELTA_STAGNATION_PENALTY" \
DELTA_NO_PROGRESS_PENALTY="$DELTA_NO_PROGRESS_PENALTY" \
DELTA_EVIDENCE_QUERY_BONUS="$DELTA_EVIDENCE_QUERY_BONUS" \
DELTA_NO_EVIDENCE_QUERY_PENALTY="$DELTA_NO_EVIDENCE_QUERY_PENALTY" \
NUM_GENS="$NUM_GENS" \
GEN_DO_SAMPLE="$GEN_DO_SAMPLE" \
GEN_TEMPERATURE="$GEN_TEMPERATURE" \
GEN_TOP_P="$GEN_TOP_P" \
GRPO_USE_DYNAMIC_SAMPLING="$GRPO_USE_DYNAMIC_SAMPLING" \
GRPO_NORMALIZE_REWARDS="$GRPO_NORMALIZE_REWARDS" \
GRPO_USE_LEAVE_ONE_OUT_BASELINE="$GRPO_USE_LEAVE_ONE_OUT_BASELINE" \
REF_POLICY_KL_PENALTY="$REF_POLICY_KL_PENALTY" \
MAX_STEPS="$RL_MAX_STEPS" \
VAL_PERIOD="$RL_VAL_PERIOD" \
SAVE_PERIOD="$RL_SAVE_PERIOD" \
MAX_NEW_TOKENS="$RL_MAX_NEW_TOKENS" \
FORCE_REBUILD_DATA=1 \
CKPT_DIR="$CKPT_DIR" \
LOG_DIR="$LOG_DIR" \
bash "$ROOT_DIR/training/nemo_rl/run_grpo_4gpu.sh"

if [[ "$SKIP_EVAL" == "1" ]]; then
  echo "==> Step 3/3 Skipped checkpoint CV eval (SKIP_EVAL=1)"
else
  echo "==> Step 3/3 Evaluate all checkpoints on held-out CV"
  CHECKPOINT_GLOB="${CKPT_DIR##$ROOT_DIR/}/*" \
  OUTPUT_ROOT="${EVAL_OUT##$ROOT_DIR/}" \
  DATASET_ROOT="${DATASET_ROOT##$ROOT_DIR/}" \
  WORLD_ROOT="${WORLD_ROOT##$ROOT_DIR/}" \
  FOLDS="$EVAL_FOLDS" \
  GPUS="$EVAL_GPUS" \
  MAX_WORKERS="$EVAL_MAX_WORKERS" \
  MAX_EVAL="$EVAL_MAX_EVAL" \
  MAX_SAFETY="$EVAL_MAX_SAFETY" \
  MAX_TOOLFAIL="$EVAL_MAX_TOOLFAIL" \
  PROTOCOL_LOCK="$PROTOCOL_LOCK" \
  bash "$ROOT_DIR/training/nemo_rl/eval_checkpoints_cv.sh"
fi
