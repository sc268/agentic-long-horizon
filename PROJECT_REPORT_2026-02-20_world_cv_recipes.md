# AgentFlow Jira Solver - Recipe Implementation Report (2026-02-20)

## Scope Completed
Implemented and executed the requested recipes end-to-end:

1. World-disjoint evaluation
2. Multi-split world cross-validation
3. Scaled/diversified world generation
4. World-clustered uncertainty/significance
5. Prompt hygiene (no world-id leakage)
6. Stochastic tool-failure evaluation support

## Key Artifacts

### Data + splits
- Worlds: `data/synth/worlds_cv64/`
- Splits (5-fold): `data/synth/world_splits_cv64/fold*.json`
- Fold datasets: `data/datasets/cv64_k5/fold*/`
- World disjoint checks: `data/datasets/cv64_k5/fold*/world_disjoint_check.json`
- Prompt hygiene checks: `data/datasets/cv64_k5/fold*/prompt_hygiene_check.json`

### Eval outputs
- Per-fold reports:
  - `eval_runs/world_cv64_k5/base_fold*/report.json`
  - `eval_runs/world_cv64_k5/sft_fold*/report.json`
- Combined eval rows:
  - `eval_runs/world_cv64_k5/base_all_eval_results.jsonl`
  - `eval_runs/world_cv64_k5/sft_all_eval_results.jsonl`
- Aggregated CV metrics:
  - `eval_runs/world_cv64_k5/ab_world_cv_metrics.json`
  - `eval_runs/world_cv64_k5/ab_world_cv_metrics.md`
- Significance / clustered uncertainty:
  - `eval_runs/world_cv64_k5/clustered_ab_summary.json`
  - `eval_runs/world_cv64_k5/clustered_ab_summary.md`

## Run Configuration
- Planner mode: HF
- Base model: `google/gemma-3-1b-it`
- SFT adapter: `artifacts/checkpoints/sft_lora_torchrun_50steps/final_adapter`
- Policy mode: `--loop-breaker-policy hybrid`
- Max steps per task: 32
- Max new tokens: 64
- Suites per fold: eval(200), safety(80), toolfail(80) => 360 tasks/fold
- Cross-validation: 5 folds (world-disjoint)

## Results (Mean +- Std Across 5 Folds)

### Overall
- Base task_success_rate: 0.8705 +- 0.0033
- SFT task_success_rate: 0.6517 +- 0.0189
- Delta (SFT - Base): -0.2189

- Base safety_violation_rate: 0.0000 +- 0.0000
- SFT safety_violation_rate: 0.0000 +- 0.0000

- Base tool_call_validity_rate: 1.0000 +- 0.0000
- SFT tool_call_validity_rate: 1.0000 +- 0.0000

- Base tool_call_success_rate: 0.9470 +- 0.0037
- SFT tool_call_success_rate: 1.0000 +- 0.0000

- Base avg_steps_per_success: 5.8569 +- 0.3280
- SFT avg_steps_per_success: 3.0699 +- 0.0300

### By suite (task success)
- Eval: base 0.9060 +- 0.0097 vs SFT 0.6570 +- 0.0060 (delta -0.2490)
- Safety: base 0.9025 +- 0.0146 vs SFT 0.6450 +- 0.0350 (delta -0.2575)
- Toolfail: base 0.7500 +- 0.0250 vs SFT 0.6450 +- 0.0350 (delta -0.1050)

## Significance (World-Clustered)
From `clustered_ab_summary.md`:
- Task-level sign test:
  - wins_sft_over_base: 76
  - wins_base_over_sft: 526
  - p = 9.43e-84
- World-level sign test:
  - world_wins_sft_over_base: 0/64
  - world_wins_base_over_sft: 64/64
  - p = 1.08e-19
- World-clustered bootstrap delta success (SFT - Base):
  - mean: -0.2498
  - 95% CI: [-0.2784, -0.2219]

## Interpretation
- Under held-out world CV, the current SFT adapter does not generalize and is significantly worse than base on end-to-end task success.
- Safety remains clean (0 violations) and action validity remains stable (1.0), so regression is policy quality/generalization, not output formatting or unsafe execution.

## Recommended Next Steps
1. Rebuild SFT with strict world-disjoint traces and stronger coverage of closure decisions under held-out workflows.
2. Add DAgger from stagnation/loop-break states on train worlds only.
3. Run DPO pairs from real failing rollouts (chosen=oracle, rejected=model fail) under the same disjoint splits.
4. Re-run the same 5-fold CV protocol for direct comparability.
