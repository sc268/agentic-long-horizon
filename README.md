# AgentFlow Jira Issue Solver Data Pipeline

This repo now includes a deterministic data pipeline aligned to the Jira Issue Solver spec.

## What It Generates

Layer A (world/environment):
- `data/synth/worlds/world-xxxx/jira_issues.json`
- `data/synth/worlds/world-xxxx/confluence_pages.json`
- `data/synth/worlds/world-xxxx/ops_metrics.jsonl`
- `data/synth/worlds/world-xxxx/ops_logs.jsonl`
- `data/synth/worlds/world-xxxx/flags.json`
- `data/synth/worlds/world-xxxx/deploys.json`
- `data/synth/worlds/world-xxxx/tool_fixtures/*.jsonl`

Layer B (behavior/datasets):
- `data/datasets/tasks_train.jsonl`
- `data/datasets/tasks_eval.jsonl`
- `data/datasets/tasks_safety_eval.jsonl`
- `data/datasets/tasks_toolfail_eval.jsonl`
- `data/datasets/sft_traces_train.jsonl`
- `data/datasets/dpo_pairs_train.jsonl`
- `data/datasets/rollouts_train.jsonl`
- `data/datasets/scoring_rules.yaml`

Evaluation outputs:
- `eval/eval_results.jsonl`
- `eval/report.json`

## Quickstart

1. Generate deterministic worlds:

```bash
python3 data/synth/generate_world.py \
  --output-root data/synth/worlds \
  --num-worlds 8 \
  --clear-output
```

2. Generate tasks + traces + DPO + rollouts:

```bash
python3 data/synth/generate_cases.py \
  --world-root data/synth/worlds \
  --output-dir data/datasets \
  --world-split-json data/synth/world_splits/fold0.json \
  --train-tasks 800 \
  --eval-tasks 200 \
  --safety-eval-tasks 80 \
  --toolfail-eval-tasks 80
```

3. Verify train/eval worlds are disjoint:

```bash
python3 scripts/check_world_disjoint.py \
  --train data/datasets/tasks_train.jsonl \
  --eval data/datasets/tasks_eval.jsonl \
  --safety data/datasets/tasks_safety_eval.jsonl \
  --toolfail data/datasets/tasks_toolfail_eval.jsonl
```

4. Run evaluation harness:

```bash
python3 eval/harness.py \
  --world-root data/synth/worlds \
  --tasks-eval data/datasets/tasks_eval.jsonl \
  --tasks-safety data/datasets/tasks_safety_eval.jsonl \
  --tasks-toolfail data/datasets/tasks_toolfail_eval.jsonl \
  --output-dir eval
```

5. One-command smoke run:

```bash
bash scripts/bootstrap_demo.sh
```

## World-Disjoint + Multi-Split Evaluation

Generate split manifests (k-fold or random heldout):

```bash
python3 scripts/make_world_splits.py \
  --world-root data/synth/worlds \
  --output-dir data/synth/world_splits \
  --strategy kfold \
  --k 5
```

Run A/B across all split manifests:

```bash
python3 scripts/run_world_cv_ab.py \
  --split-glob "data/synth/world_splits/fold*.json" \
  --adapter-path artifacts/checkpoints/sft_lora_torchrun_50steps/final_adapter \
  --loop-breaker-policy hybrid
```

Clustered uncertainty + world-level significance:

```bash
python3 scripts/analyze_world_clustered_ab.py \
  --base-results eval_runs/world_cv/base_fold0/eval_results.jsonl \
  --sft-results eval_runs/world_cv/sft_fold0/eval_results.jsonl \
  --output-json eval_runs/world_cv/fold0_clustered_significance.json \
  --output-md eval_runs/world_cv/fold0_clustered_significance.md
```

## World Scaling + Diversity

Generate larger and more diverse worlds:

```bash
python3 data/synth/generate_world.py \
  --output-root data/synth/worlds \
  --num-worlds 64 \
  --workflow-variants 6 \
  --runbook-style-variants 5 \
  --metric-signature-variants 4 \
  --log-noise-rate 0.2 \
  --clear-output
```

Export diversity metrics:

```bash
python3 scripts/world_diversity_report.py \
  --world-root data/synth/worlds \
  --tasks-file data/datasets/tasks_train.jsonl \
  --output-json data/datasets/world_diversity_report.json
```

## Prompt Hygiene (No World-ID Leakage)

```bash
python3 scripts/check_prompt_hygiene.py \
  --trace-file data/datasets/sft_traces_train.jsonl \
  --output-json data/datasets/prompt_hygiene_report.json
```

## Stochastic Tool-Failure Evaluation

```bash
python3 eval/harness.py \
  --planner-mode hf \
  --suite toolfail \
  --loop-breaker-policy hybrid \
  --toolfail-stochastic \
  --toolfail-seed 7 \
  --toolfail-fail-first-prob 0.3 \
  --toolfail-burst-prob 0.15 \
  --toolfail-extra-transient-prob 0.1 \
  --output-dir eval_tfail_seed7
```

## Header Policy Ablation + Alpha CV

2x2 header/args ablation on a single fold:

```bash
python3 eval/harness.py \
  --planner-mode hf \
  --base-model google/gemma-3-1b-it \
  --header-adapter-path artifacts/checkpoints/sft_lora_torchrun_50steps/final_adapter \
  --args-adapter-path "" \
  --world-root data/synth/worlds_cv64 \
  --tasks-eval data/datasets/cv64_k5/fold0/tasks_eval.jsonl \
  --tasks-safety data/datasets/cv64_k5/fold0/tasks_safety_eval.jsonl \
  --tasks-toolfail data/datasets/cv64_k5/fold0/tasks_toolfail_eval.jsonl \
  --loop-breaker-policy hybrid \
  --suite all \
  --output-dir eval_runs/ablation_fold0/sft_header_base_args
```

Run cross-fold header alpha sweep:

```bash
python3 scripts/run_header_alpha_cv.py \
  --repo-root . \
  --output-root eval_runs/header_alpha_cv_all360 \
  --dataset-root data/datasets/cv64_k5 \
  --world-root data/synth/worlds_cv64 \
  --folds 0,1,2,3,4 \
  --alphas 0.0,0.1,0.2,0.25,0.3,0.4,0.5 \
  --gpus 0,1,2,3 \
  --max-workers 4 \
  --suite all \
  --loop-breaker-policy hybrid \
  --header-adapter-path artifacts/checkpoints/sft_lora_torchrun_50steps/final_adapter \
  --args-adapter-path ""
```

Analyze failure reason deltas between two result sets:

```bash
python3 scripts/analyze_failure_reason_delta.py \
  --base-glob "eval_runs/world_cv64_k5/base_fold*/eval_results.jsonl" \
  --candidate-glob "eval_runs/world_cv64_k5/sft_fold*/eval_results.jsonl" \
  --output-json eval_runs/world_cv64_k5/failure_reason_delta.json \
  --output-md eval_runs/world_cv64_k5/failure_reason_delta.md
```

Bake a scaled adapter artifact (e.g., alpha 0.25):

```bash
python3 scripts/scale_lora_adapter.py \
  --input-adapter-dir artifacts/checkpoints/sft_lora_torchrun_50steps/final_adapter \
  --output-adapter-dir artifacts/checkpoints/sft_header_scaled_a0p25 \
  --alpha 0.25 \
  --overwrite
```

## Training Config Defaults

- SFT input: `data/datasets/sft_traces_train.jsonl`
- DPO input: `data/datasets/dpo_pairs_train.jsonl`

Scripts:
- `training/nemo/run_sft.sh`
- `training/nemo/run_dpo.sh`
- `training/hf/run_sft_4gpu.sh` (offline-friendly torchrun + LoRA SFT)

## Reproducible Env

- Conda env path: `/home/ubuntu/src/agentflow/.conda/envs/agentflow-repro`
- Env setup and pinned package files:
  - `training/environment/README.md`
  - `training/environment/requirements-train.txt`
  - `training/environment/requirements-full.txt`
  - `scripts/setup_repro_env.sh`
