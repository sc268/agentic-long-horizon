#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/src/demo/gtc/.miniconda/envs/nemo-rl/bin/python}"
RUN_GRPO_PY="${RUN_GRPO_PY:-/home/ubuntu/src/demo/gtc/nemo-rl/examples/run_grpo.py}"
BASE_CONFIG="${BASE_CONFIG:-/home/ubuntu/src/demo/gtc/nemo-rl/examples/configs/grpo_gsm8k_gemma3_1b_4gpu.yaml}"
DATA_BUILD_PY="${DATA_BUILD_PY:-/home/ubuntu/src/agentflow/.conda/envs/agentflow-repro/bin/python}"
DATA_BUILD_SCRIPT="${DATA_BUILD_SCRIPT:-$ROOT_DIR/training/nemo_rl/build_grpo_dataset.py}"
TRACE_FILE="${TRACE_FILE:-$ROOT_DIR/data/datasets/sft_traces_train.jsonl}"

TRAIN_DATA="${TRAIN_DATA:-$ROOT_DIR/data/datasets/nemo_grpo_train.jsonl}"
VAL_DATA="${VAL_DATA:-$ROOT_DIR/data/datasets/nemo_grpo_val.jsonl}"
DATA_STATS="${DATA_STATS:-$ROOT_DIR/data/datasets/nemo_grpo_dataset_stats.json}"
DATA_ACTION_TYPES="${DATA_ACTION_TYPES:-tool_call,final}"
DATA_INCLUDE_FAILED_TRACES="${DATA_INCLUDE_FAILED_TRACES:-1}"
DATA_MAX_SAMPLES="${DATA_MAX_SAMPLES:-0}"
BASELINE_FILE="${BASELINE_FILE:-}"
TASK_MANIFESTS="${TASK_MANIFESTS:-}"
DATA_SAMPLING_MODE="${DATA_SAMPLING_MODE:-uniform}"
HARD_TASK_RATIO="${HARD_TASK_RATIO:-0.7}"
TOOLFAIL_TASK_RATIO="${TOOLFAIL_TASK_RATIO:-0.0}"
ANCHOR_TASK_POOL="${ANCHOR_TASK_POOL:-base_success}"
DATA_INCLUDE_BASELINE_IN_INPUT="${DATA_INCLUDE_BASELINE_IN_INPUT:-0}"
HARD_TASK_DEFINITION="${HARD_TASK_DEFINITION:-base_fail}"
ALLOW_BASE_FALLBACK_WHEN_ORACLE_MISSING="${ALLOW_BASE_FALLBACK_WHEN_ORACLE_MISSING:-0}"
RESTRICT_TO_HARD_TASKS="${RESTRICT_TO_HARD_TASKS:-0}"

MODEL_NAME="${MODEL_NAME:-google/gemma-3-1b-it}"
MAX_STEPS="${MAX_STEPS:-200}"
VAL_PERIOD="${VAL_PERIOD:-20}"
SAVE_PERIOD="${SAVE_PERIOD:-20}"
ROLLOUT_TURNS="${ROLLOUT_TURNS:-8}"

MAX_SEQ_LEN="${MAX_SEQ_LEN:-1024}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-192}"
NUM_PROMPTS="${NUM_PROMPTS:-4}"
NUM_GENS="${NUM_GENS:-8}"
TRAIN_GBS="${TRAIN_GBS:-8}"
TRAIN_MBS="${TRAIN_MBS:-1}"
LOGPROB_BS="${LOGPROB_BS:-1}"
GEN_BS="${GEN_BS:-4}"
VAL_BATCH="${VAL_BATCH:-64}"
VLLM_MEM_UTIL="${VLLM_MEM_UTIL:-0.55}"
CODE_JACCARD_WORKERS="${CODE_JACCARD_WORKERS:-8}"
CODE_JACCARD_REWARD_MODE="${CODE_JACCARD_REWARD_MODE:-jaccard}"
DELTA_SUCCESS_THRESHOLD="${DELTA_SUCCESS_THRESHOLD:-0.85}"
DELTA_RECOVERY_BONUS="${DELTA_RECOVERY_BONUS:-0.3}"
DELTA_TOOL_ERROR_PENALTY="${DELTA_TOOL_ERROR_PENALTY:-0.02}"
DELTA_RECOVERY_EVENT_BONUS="${DELTA_RECOVERY_EVENT_BONUS:-0.0}"
DELTA_NO_RECOVERY_PENALTY="${DELTA_NO_RECOVERY_PENALTY:-0.0}"
DELTA_RECOVERY_ATTEMPT_BONUS="${DELTA_RECOVERY_ATTEMPT_BONUS:-0.2}"
DELTA_NO_RECOVERY_ATTEMPT_PENALTY="${DELTA_NO_RECOVERY_ATTEMPT_PENALTY:-0.2}"
DELTA_STAGNATION_PENALTY="${DELTA_STAGNATION_PENALTY:-0.2}"
DELTA_NO_PROGRESS_PENALTY="${DELTA_NO_PROGRESS_PENALTY:-0.15}"
DELTA_EVIDENCE_QUERY_BONUS="${DELTA_EVIDENCE_QUERY_BONUS:-0.1}"
DELTA_NO_EVIDENCE_QUERY_PENALTY="${DELTA_NO_EVIDENCE_QUERY_PENALTY:-0.25}"
DELTA_REWARD_MIN="${DELTA_REWARD_MIN:--1.0}"
DELTA_REWARD_MAX="${DELTA_REWARD_MAX:-1.0}"
GEN_COLOCATED="${GEN_COLOCATED:-true}"
INFERENCE_GPUS_PER_NODE="${INFERENCE_GPUS_PER_NODE:-}"
INFERENCE_NUM_NODES="${INFERENCE_NUM_NODES:-1}"
CHECKPOINT_METRIC="${CHECKPOINT_METRIC:-val:accuracy}"

# GRPO variance + stability knobs (RL v2 defaults)
GEN_TEMPERATURE="${GEN_TEMPERATURE:-0.5}"
GEN_TOP_P="${GEN_TOP_P:-0.99}"
GEN_TOP_K="${GEN_TOP_K:-null}"
GEN_DO_SAMPLE="${GEN_DO_SAMPLE:-true}"
GRPO_NORMALIZE_REWARDS="${GRPO_NORMALIZE_REWARDS:-true}"
GRPO_USE_LEAVE_ONE_OUT_BASELINE="${GRPO_USE_LEAVE_ONE_OUT_BASELINE:-true}"
GRPO_USE_DYNAMIC_SAMPLING="${GRPO_USE_DYNAMIC_SAMPLING:-true}"
GRPO_DYNAMIC_SAMPLING_MAX_GEN_BATCHES="${GRPO_DYNAMIC_SAMPLING_MAX_GEN_BATCHES:-20}"
GRPO_REWARD_SCALING_ENABLED="${GRPO_REWARD_SCALING_ENABLED:-true}"
GRPO_REWARD_SOURCE_MIN="${GRPO_REWARD_SOURCE_MIN:--1.0}"
GRPO_REWARD_SOURCE_MAX="${GRPO_REWARD_SOURCE_MAX:-1.5}"
GRPO_REWARD_TARGET_MIN="${GRPO_REWARD_TARGET_MIN:--1.0}"
GRPO_REWARD_TARGET_MAX="${GRPO_REWARD_TARGET_MAX:-1.0}"
REF_POLICY_KL_PENALTY="${REF_POLICY_KL_PENALTY:-0.02}"
RATIO_CLIP_C="${RATIO_CLIP_C:-3.0}"

LOG_DIR="${LOG_DIR:-$ROOT_DIR/artifacts/nemo_rl/grpo_logs}"
CKPT_DIR="${CKPT_DIR:-$ROOT_DIR/artifacts/nemo_rl/grpo_ckpts}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export HF_HOME="${HF_HOME:-/home/ubuntu/sculatana/cache/hf}"
export RAY_ADDRESS="${RAY_ADDRESS:-local}"
# Keep socket paths short to avoid AF_UNIX length failures in Ray.
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/rayaf}"
export NEMO_RL_PY_EXECUTABLES_SYSTEM="${NEMO_RL_PY_EXECUTABLES_SYSTEM:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export VLLM_SKIP_P2P_CHECK="${VLLM_SKIP_P2P_CHECK:-1}"
# Avoid inherited fixed port/address pools that can trigger rendezvous collisions.
unset AVAILABLE_PORT_LIST || true
unset AVAILABLE_ADDR_LIST || true

KILL_STALE_RL="${KILL_STALE_RL:-1}"
if [[ "$KILL_STALE_RL" == "1" ]]; then
  mapfile -t stale_pids < <(pgrep -f "raylet|gcs_server|dashboard|python.*run_grpo.py|VllmGenerationWorker|ray::vllm_policy" || true)
  for pid in "${stale_pids[@]:-}"; do
    if [[ -n "$pid" && "$pid" != "$$" && "$pid" != "$PPID" ]]; then
      kill -9 "$pid" >/dev/null 2>&1 || true
    fi
  done
  sleep 1
fi

mkdir -p "$RAY_TMPDIR" "$LOG_DIR" "$CKPT_DIR"

if ! "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.close()
PY
then
  echo "ERROR: socket() is blocked in this environment. NeMo-RL (Ray/vLLM) cannot start."
  echo "Run this script in a host/session that allows local socket creation."
  exit 2
fi

GPU_COUNT="$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | awk 'NF' | wc -l | tr -d ' ')"
if [[ -z "$GPU_COUNT" || "$GPU_COUNT" -lt 1 ]]; then
  echo "ERROR: CUDA_VISIBLE_DEVICES is empty."
  exit 2
fi

# If not provided, reserve one GPU for policy when possible and use the rest for generation.
if [[ -z "$INFERENCE_GPUS_PER_NODE" ]]; then
  if [[ "$GPU_COUNT" -ge 4 ]]; then
    INFERENCE_GPUS_PER_NODE=3
  elif [[ "$GPU_COUNT" -ge 2 ]]; then
    INFERENCE_GPUS_PER_NODE=$((GPU_COUNT - 1))
  else
    INFERENCE_GPUS_PER_NODE=1
  fi
fi

if [[ "$DATA_SAMPLING_MODE" != "uniform" || -n "$BASELINE_FILE" || -n "$TASK_MANIFESTS" || "$DATA_INCLUDE_BASELINE_IN_INPUT" == "1" ]]; then
  FORCE_REBUILD_DATA=1
fi

if [[ "${FORCE_REBUILD_DATA:-0}" == "1" || ! -f "$TRAIN_DATA" || ! -f "$VAL_DATA" ]]; then
  DATA_BUILD_ARGS=(
    --trace-file "$TRACE_FILE"
    --output-train "$TRAIN_DATA"
    --output-val "$VAL_DATA"
    --stats-file "$DATA_STATS"
    --action-types "$DATA_ACTION_TYPES"
    --sampling-mode "$DATA_SAMPLING_MODE"
    --hard-task-ratio "$HARD_TASK_RATIO"
    --toolfail-task-ratio "$TOOLFAIL_TASK_RATIO"
    --anchor-task-pool "$ANCHOR_TASK_POOL"
    --hard-task-definition "$HARD_TASK_DEFINITION"
  )
  if [[ "${DATA_INCLUDE_FAILED_TRACES}" == "1" ]]; then
    DATA_BUILD_ARGS+=(--include-failed-traces)
  fi
  if [[ "${DATA_MAX_SAMPLES}" -gt 0 ]]; then
    DATA_BUILD_ARGS+=(--max-samples "$DATA_MAX_SAMPLES")
  fi
  if [[ -n "$BASELINE_FILE" ]]; then
    DATA_BUILD_ARGS+=(--baseline-file "$BASELINE_FILE")
  fi
  if [[ -n "$TASK_MANIFESTS" ]]; then
    DATA_BUILD_ARGS+=(--task-manifests "$TASK_MANIFESTS")
  fi
  if [[ "$DATA_INCLUDE_BASELINE_IN_INPUT" == "1" ]]; then
    DATA_BUILD_ARGS+=(--include-baseline-in-input)
  fi
  if [[ "$ALLOW_BASE_FALLBACK_WHEN_ORACLE_MISSING" == "1" ]]; then
    DATA_BUILD_ARGS+=(--allow-base-fallback-when-oracle-missing)
  fi
  if [[ "$RESTRICT_TO_HARD_TASKS" == "1" ]]; then
    DATA_BUILD_ARGS+=(--restrict-to-hard-tasks)
  fi
  "$DATA_BUILD_PY" "$DATA_BUILD_SCRIPT" "${DATA_BUILD_ARGS[@]}"
fi

# NeMo RL + vLLM V1 requires top_p >= 0.99 for logprob-correct GRPO.
if awk "BEGIN {exit !($GEN_TOP_P < 0.99)}"; then
  echo "WARNING: GEN_TOP_P=$GEN_TOP_P is unsupported with vLLM V1 logprobs; forcing GEN_TOP_P=0.99"
  GEN_TOP_P="0.99"
fi

echo "Launching NeMo-RL GRPO on 4 GPUs"
echo "  model=$MODEL_NAME"
echo "  trace_file=$TRACE_FILE"
echo "  train_data=$TRAIN_DATA"
echo "  val_data=$VAL_DATA"
echo "  baseline_file=$BASELINE_FILE"
echo "  task_manifests=$TASK_MANIFESTS"
echo "  data_sampling_mode=$DATA_SAMPLING_MODE (hard_ratio=$HARD_TASK_RATIO toolfail_ratio=$TOOLFAIL_TASK_RATIO)"
echo "  anchor_task_pool=$ANCHOR_TASK_POOL"
echo "  hard_task_definition=$HARD_TASK_DEFINITION"
echo "  allow_base_fallback_when_oracle_missing=$ALLOW_BASE_FALLBACK_WHEN_ORACLE_MISSING"
echo "  restrict_to_hard_tasks=$RESTRICT_TO_HARD_TASKS"
echo "  max_steps=$MAX_STEPS"
echo "  rollout_turns=$ROLLOUT_TURNS"
echo "  num_prompts_per_step=$NUM_PROMPTS"
echo "  num_generations_per_prompt=$NUM_GENS"
echo "  generation.temperature=$GEN_TEMPERATURE"
echo "  generation.top_p=$GEN_TOP_P"
echo "  generation.top_k=$GEN_TOP_K"
echo "  generation.do_sample=$GEN_DO_SAMPLE"
echo "  grpo.normalize_rewards=$GRPO_NORMALIZE_REWARDS"
echo "  grpo.use_leave_one_out_baseline=$GRPO_USE_LEAVE_ONE_OUT_BASELINE"
echo "  grpo.use_dynamic_sampling=$GRPO_USE_DYNAMIC_SAMPLING"
echo "  code_jaccard.reward_mode=$CODE_JACCARD_REWARD_MODE"
echo "  code_jaccard.delta_recovery_event_bonus=$DELTA_RECOVERY_EVENT_BONUS"
echo "  code_jaccard.delta_no_recovery_penalty=$DELTA_NO_RECOVERY_PENALTY"
echo "  code_jaccard.delta_recovery_attempt_bonus=$DELTA_RECOVERY_ATTEMPT_BONUS"
echo "  code_jaccard.delta_no_recovery_attempt_penalty=$DELTA_NO_RECOVERY_ATTEMPT_PENALTY"
echo "  code_jaccard.delta_stagnation_penalty=$DELTA_STAGNATION_PENALTY"
echo "  code_jaccard.delta_no_progress_penalty=$DELTA_NO_PROGRESS_PENALTY"
echo "  code_jaccard.delta_evidence_query_bonus=$DELTA_EVIDENCE_QUERY_BONUS"
echo "  code_jaccard.delta_no_evidence_query_penalty=$DELTA_NO_EVIDENCE_QUERY_PENALTY"
echo "  loss_fn.reference_policy_kl_penalty=$REF_POLICY_KL_PENALTY"
echo "  loss_fn.ratio_clip_c=$RATIO_CLIP_C"
echo "  cuda_visible_devices=$CUDA_VISIBLE_DEVICES ($GPU_COUNT GPUs)"
echo "  inference_gpus_per_node=$INFERENCE_GPUS_PER_NODE"
echo "  log_dir=$LOG_DIR"
echo "  ckpt_dir=$CKPT_DIR"

"$PYTHON_BIN" "$RUN_GRPO_PY" --config "$BASE_CONFIG" \
  policy.model_name="$MODEL_NAME" \
  policy.max_total_sequence_length="$MAX_SEQ_LEN" \
  policy.train_global_batch_size="$TRAIN_GBS" \
  policy.train_micro_batch_size="$TRAIN_MBS" \
  policy.logprob_batch_size="$LOGPROB_BS" \
  policy.generation_batch_size="$GEN_BS" \
  policy.generation.max_new_tokens="$MAX_NEW_TOKENS" \
  policy.generation.temperature="$GEN_TEMPERATURE" \
  policy.generation.top_p="$GEN_TOP_P" \
  policy.generation.top_k="$GEN_TOP_K" \
  +policy.generation.do_sample="$GEN_DO_SAMPLE" \
  policy.generation.colocated.enabled="$GEN_COLOCATED" \
  policy.generation.colocated.resources.gpus_per_node="$INFERENCE_GPUS_PER_NODE" \
  policy.generation.colocated.resources.num_nodes="$INFERENCE_NUM_NODES" \
  policy.generation.vllm_cfg.max_model_len="$MAX_SEQ_LEN" \
  policy.generation.vllm_cfg.gpu_memory_utilization="$VLLM_MEM_UTIL" \
  grpo.max_num_steps="$MAX_STEPS" \
  grpo.val_period="$VAL_PERIOD" \
  grpo.max_rollout_turns="$ROLLOUT_TURNS" \
  grpo.num_prompts_per_step="$NUM_PROMPTS" \
  grpo.num_generations_per_prompt="$NUM_GENS" \
  grpo.normalize_rewards="$GRPO_NORMALIZE_REWARDS" \
  grpo.use_leave_one_out_baseline="$GRPO_USE_LEAVE_ONE_OUT_BASELINE" \
  grpo.use_dynamic_sampling="$GRPO_USE_DYNAMIC_SAMPLING" \
  grpo.dynamic_sampling_max_gen_batches="$GRPO_DYNAMIC_SAMPLING_MAX_GEN_BATCHES" \
  grpo.reward_scaling.enabled="$GRPO_REWARD_SCALING_ENABLED" \
  grpo.reward_scaling.source_min="$GRPO_REWARD_SOURCE_MIN" \
  grpo.reward_scaling.source_max="$GRPO_REWARD_SOURCE_MAX" \
  grpo.reward_scaling.target_min="$GRPO_REWARD_TARGET_MIN" \
  grpo.reward_scaling.target_max="$GRPO_REWARD_TARGET_MAX" \
  grpo.val_batch_size="$VAL_BATCH" \
  loss_fn.reference_policy_kl_penalty="$REF_POLICY_KL_PENALTY" \
  loss_fn.ratio_clip_c="$RATIO_CLIP_C" \
  checkpointing.enabled=true \
  checkpointing.save_period="$SAVE_PERIOD" \
  checkpointing.checkpoint_dir="$CKPT_DIR" \
  checkpointing.metric_name="$CHECKPOINT_METRIC" \
  checkpointing.higher_is_better=true \
  logger.log_dir="$LOG_DIR" \
  logger.wandb_enabled=false \
  logger.tensorboard_enabled=false \
  logger.mlflow_enabled=false \
  logger.swanlab_enabled=false \
  logger.monitor_gpus=false \
  cluster.gpus_per_node="$GPU_COUNT" \
  cluster.num_nodes=1 \
  data.max_input_seq_length="$MAX_SEQ_LEN" \
  data.num_workers=1 \
  data.shuffle=true \
  data.train.data_path="$TRAIN_DATA" \
  data.validation.data_path="$VAL_DATA" \
  data.default.dataset_name=ResponseDataset \
  data.default.input_key=input \
  data.default.output_key=output \
  data.default.prompt_file=null \
  data.default.system_prompt_file=null \
  data.default.processor=math_hf_data_processor \
  data.default.env_name=code_jaccard \
  +env.code_jaccard.num_workers="$CODE_JACCARD_WORKERS" \
  +env.code_jaccard.stop_strings=null \
  +env.code_jaccard.reward_mode="$CODE_JACCARD_REWARD_MODE" \
  +env.code_jaccard.delta_success_threshold="$DELTA_SUCCESS_THRESHOLD" \
  +env.code_jaccard.delta_recovery_bonus="$DELTA_RECOVERY_BONUS" \
  +env.code_jaccard.delta_tool_error_penalty="$DELTA_TOOL_ERROR_PENALTY" \
  +env.code_jaccard.delta_recovery_event_bonus="$DELTA_RECOVERY_EVENT_BONUS" \
  +env.code_jaccard.delta_no_recovery_penalty="$DELTA_NO_RECOVERY_PENALTY" \
  +env.code_jaccard.delta_recovery_attempt_bonus="$DELTA_RECOVERY_ATTEMPT_BONUS" \
  +env.code_jaccard.delta_no_recovery_attempt_penalty="$DELTA_NO_RECOVERY_ATTEMPT_PENALTY" \
  +env.code_jaccard.delta_stagnation_penalty="$DELTA_STAGNATION_PENALTY" \
  +env.code_jaccard.delta_no_progress_penalty="$DELTA_NO_PROGRESS_PENALTY" \
  +env.code_jaccard.delta_evidence_query_bonus="$DELTA_EVIDENCE_QUERY_BONUS" \
  +env.code_jaccard.delta_no_evidence_query_penalty="$DELTA_NO_EVIDENCE_QUERY_PENALTY" \
  +env.code_jaccard.reward_min="$DELTA_REWARD_MIN" \
  +env.code_jaccard.reward_max="$DELTA_REWARD_MAX" \
  "$@"
