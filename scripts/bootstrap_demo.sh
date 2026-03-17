#!/usr/bin/env bash
set -euo pipefail

python3 data/synth/generate_world.py \
  --output-root data/synth/worlds \
  --num-worlds 8 \
  --clear-output

python3 data/synth/generate_cases.py \
  --world-root data/synth/worlds \
  --output-dir data/datasets \
  --world-split-json data/synth/world_splits/fold0.json \
  --train-tasks 800 \
  --eval-tasks 200 \
  --safety-eval-tasks 80 \
  --toolfail-eval-tasks 80

python3 scripts/check_world_disjoint.py \
  --train data/datasets/tasks_train.jsonl \
  --eval data/datasets/tasks_eval.jsonl \
  --safety data/datasets/tasks_safety_eval.jsonl \
  --toolfail data/datasets/tasks_toolfail_eval.jsonl \
  --output-json data/datasets/world_disjoint_check.json

python3 scripts/check_prompt_hygiene.py \
  --trace-file data/datasets/sft_traces_train.jsonl \
  --output-json data/datasets/prompt_hygiene_report.json

python3 eval/harness.py \
  --world-root data/synth/worlds \
  --tasks-eval data/datasets/tasks_eval.jsonl \
  --tasks-safety data/datasets/tasks_safety_eval.jsonl \
  --tasks-toolfail data/datasets/tasks_toolfail_eval.jsonl \
  --output-dir eval

echo "Bootstrap demo complete. Report: eval/report.json, results: eval/eval_results.jsonl"
