#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.conda/envs/agentflow-repro/bin/python}"
BUILD_SCRIPT="${BUILD_SCRIPT:-$ROOT_DIR/scripts/build_base_task_baseline.py}"

FOLD="${FOLD:-0}"
NUM_SHARDS="${NUM_SHARDS:-4}"
GPUS="${GPUS:-0,1,2,3}"
DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/data/datasets/cv64_k5}"
WORLD_ROOT="${WORLD_ROOT:-$ROOT_DIR/data/synth/worlds_cv64}"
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

TASKS="$DATASET_ROOT/fold${FOLD}/tasks_train.jsonl"
MERGED_BASELINE="$OUTPUT_ROOT/fold${FOLD}_base_baseline.jsonl"
MERGED_SUMMARY="$OUTPUT_ROOT/fold${FOLD}_base_baseline.summary.json"

mkdir -p "$OUTPUT_ROOT"
IFS=',' read -r -a GPU_LIST <<< "$GPUS"
if [[ "${#GPU_LIST[@]}" -lt "$NUM_SHARDS" ]]; then
  echo "ERROR: NUM_SHARDS=$NUM_SHARDS requires at least $NUM_SHARDS GPU ids in GPUS=$GPUS"
  exit 2
fi

echo "Building sharded base baseline"
echo "  fold=$FOLD num_shards=$NUM_SHARDS gpus=$GPUS"
echo "  tasks=$TASKS"

pids=()
for (( shard=0; shard<NUM_SHARDS; shard++ )); do
  gpu="${GPU_LIST[$shard]}"
  out="$OUTPUT_ROOT/fold${FOLD}_base_baseline.shard${shard}.jsonl"
  summary="$OUTPUT_ROOT/fold${FOLD}_base_baseline.shard${shard}.summary.json"
  log="$OUTPUT_ROOT/fold${FOLD}_base_baseline.shard${shard}.log"
  echo "  shard=$shard gpu=$gpu out=$out"
  EXTRA_ARGS=()
  if [[ "$INCLUDE_ORACLE_LABELS" == "1" ]]; then
    EXTRA_ARGS+=(--include-oracle-labels --oracle-max-steps-per-task "$ORACLE_MAX_STEPS_PER_TASK")
  fi
  CUDA_VISIBLE_DEVICES="$gpu" \
  "$PYTHON_BIN" "$BUILD_SCRIPT" \
    --tasks "$TASKS" \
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
    --num-shards "$NUM_SHARDS" \
    --shard-index "$shard" \
    "${EXTRA_ARGS[@]}" \
    >"$log" 2>&1 &
  pids+=("$!")
done

for pid in "${pids[@]}"; do
  wait "$pid"
done

SHARD_GLOB="$OUTPUT_ROOT/fold${FOLD}_base_baseline.shard*.jsonl"
"$PYTHON_BIN" - <<PY
import json
from pathlib import Path

files = sorted(Path("$OUTPUT_ROOT").glob(f"fold${FOLD}_base_baseline.shard*.jsonl"))
if not files:
    raise SystemExit("No shard outputs found")

rows = {}
for path in files:
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        task_id = str(row.get("task_id", "")).strip()
        if not task_id:
            continue
        rows[task_id] = row

ordered = [rows[k] for k in sorted(rows.keys())]
out_path = Path("$MERGED_BASELINE")
out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", encoding="utf-8") as f:
    for row in ordered:
        f.write(json.dumps(row, ensure_ascii=True) + "\\n")

successes = sum(int(bool(r.get("base_success", 0))) for r in ordered)
oracle_rows = [r for r in ordered if "oracle_success" in r]
oracle_successes = sum(int(bool(r.get("oracle_success", 0))) for r in oracle_rows)
solvable_gap_tasks = sum(int(bool(r.get("solvable_gap", 0))) for r in ordered)
oracle_recovery_event_alt_tasks = sum(int(bool(r.get("oracle_recovery_event_alt", 0))) for r in ordered)
oracle_recovery_gap_tasks = sum(
    int(
        int(bool(r.get("base_success", 1))) == 0
        and int(bool(r.get("oracle_success", 0))) == 1
        and int(bool(r.get("oracle_had_tool_error", 0))) == 1
        and int(bool(r.get("oracle_recovery_event_alt", 0))) == 1
    )
    for r in ordered
)
summary = {
    "tasks": len(ordered),
    "success_rate": round(successes / max(1, len(ordered)), 6),
    "hard_tasks": int(sum(1 for r in ordered if int(r.get("base_success", 1)) == 0)),
    "had_tool_error_tasks": int(sum(1 for r in ordered if int(r.get("base_had_tool_error", 0)) == 1)),
    "include_oracle_labels": bool(oracle_rows),
    "oracle_success_rate": round(oracle_successes / max(1, len(oracle_rows)), 6) if oracle_rows else 0.0,
    "oracle_recovery_event_alt_tasks": int(oracle_recovery_event_alt_tasks),
    "oracle_recovery_gap_tasks": int(oracle_recovery_gap_tasks),
    "solvable_gap_tasks": int(solvable_gap_tasks),
    "merge": {
        "num_shards": int($NUM_SHARDS),
        "files": [str(p) for p in files],
    },
}
Path("$MERGED_SUMMARY").write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")
print(json.dumps({"ok": True, "output": str(out_path), "tasks": len(ordered)}, ensure_ascii=True))
PY

echo "Merged baseline:"
echo "  $MERGED_BASELINE"
echo "  $MERGED_SUMMARY"
