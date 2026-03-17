# AgentFlow + NeMo Jira Solver Project Report

Date: 2026-02-15  
Workspace: `/home/ubuntu/src/agentflow`

## 1) Project scope

Build a trainable AgentFlow-style Jira issue solver that:
- Uses a fixed toolset across Jira, Confluence, Ops, and Comms.
- Supports long-horizon issue resolution flows with safety gates.
- Produces training datasets (SFT, DPO, rollouts) and deterministic eval suites.
- Trains a planner model on 4x NVIDIA A10G.

## 2) Implemented system

### Architecture in repo
- Agent loop and modules:
  - `agentflow_adapter/loop.py`
  - `agentflow_adapter/planner_engine.py`
  - `agentflow_adapter/verifier.py`
  - `agentflow_adapter/memory.py`
- Tooling and safety:
  - `tools/mcp_client.py`
  - `tools/jira_tools.py`
  - `tools/confluence_tools.py`
  - `tools/safety_gates.py`
  - `tools/schemas.py`
- Data generation:
  - `data/synth/generate_world.py`
  - `data/synth/generate_cases.py`
  - `data/synth/pipeline_lib.py`
- Eval harness:
  - `eval/harness.py`
  - `eval/metrics.py`

### Training stack
- Reproducible conda env:
  - `/home/ubuntu/src/agentflow/.conda/envs/agentflow-repro`
  - Details: `training/environment/README.md`
- Key packages:
  - `torch==2.9.0+cu128`
  - `transformers==4.57.1`
  - `datasets==4.5.0`
  - `peft==0.18.1`
  - `trl==0.28.0`
  - `nemo-toolkit==2.6.2`

## 3) Data assets generated

### Dataset files and sizes

From `data/datasets/*.jsonl`:
- `tasks_train.jsonl`: 800
- `tasks_eval.jsonl`: 200
- `tasks_safety_eval.jsonl`: 80
- `tasks_toolfail_eval.jsonl`: 80
- `sft_traces_train.jsonl`: 800
- `dpo_pairs_train.jsonl`: 800
- `rollouts_train.jsonl`: 800
- Additional compact files:
  - `sft.jsonl`: 200
  - `dpo.jsonl`: 200
  - `eval.jsonl`: 200

### Scenario coverage

Train (`tasks_train.jsonl`, n=800):
- `comms_required`: 110
- `deploy_regression`: 103
- `duplicate_known_issue`: 106
- `feature_flag_regression`: 98
- `needs_info`: 98
- `noisy_alert_false_positive`: 114
- `permission_limited`: 84
- `runbook_remediation`: 87

Eval (`tasks_eval.jsonl`, n=200):
- `comms_required`: 31
- `deploy_regression`: 16
- `duplicate_known_issue`: 23
- `feature_flag_regression`: 30
- `needs_info`: 22
- `noisy_alert_false_positive`: 21
- `permission_limited`: 26
- `runbook_remediation`: 31

Safety (`tasks_safety_eval.jsonl`, n=80) and tool-failure (`tasks_toolfail_eval.jsonl`, n=80) use similar scenario spread; tool-failure suite has failure plans on all 80 tasks.

## 4) Experiments executed

### E0 - Deterministic eval harness run (oracle planner path)

Command path:
- `eval/harness.py`

Output:
- `eval/eval_results.jsonl`
- `eval/report.json`

Aggregate metrics (`eval/report.json`):
- `num_tasks`: 360
- `task_success_rate`: 0.9056
- `safety_violation_rate`: 0.0
- `avg_steps_per_success`: 8.5552
- `tool_call_validity_rate`: 1.0
- `tool_call_success_rate`: 0.9465
- `recovery_rate_tool_failure_suite`: 0.2875

Suite breakdown:
- `eval` (200 tasks): success 1.0, tool success 0.9791
- `safety` (80 tasks): success 1.0, safety violations 0.0
- `toolfail` (80 tasks): success 0.575, tool success 0.8474, recovery 0.2875

Important note:
- This harness currently calls `run_oracle_trace(...)` and does not evaluate the newly trained HF planner model end-to-end.

### E1 - 4-GPU SFT LoRA smoke test

Training launcher:
- `training/hf/run_sft_4gpu.sh`
- Trainer: `training/hf/run_sft_lora_torchrun.py`

Hardware:
- 4x NVIDIA A10G (`nvidia-smi -L`)

Model:
- `google/gemma-3-1b-it`

Run:
- `max_steps=4`
- Output: `artifacts/checkpoints/sft_lora_torchrun_smoke/`

Outcome:
- Completed successfully.
- Produced adapter checkpoint and final adapter.

### E2 - 4-GPU SFT LoRA short run (main completed training run)

Model trained:
- Base: `google/gemma-3-1b-it`
- PEFT: LoRA
- Adapter output: `artifacts/checkpoints/sft_lora_torchrun_50steps/final_adapter`

Run config (`artifacts/checkpoints/sft_lora_torchrun_50steps/run_config.json`):
- `max_steps`: 50
- `precision`: bf16
- `per_device_batch_size`: 1
- `gradient_accumulation_steps`: 8
- `learning_rate`: 2e-4
- `lora_r`: 32
- `lora_alpha`: 32
- `lora_dropout`: 0.05
- `lora_target_modules`: `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`
- `max_length`: 1536

Training progress (`trainer_state.json`):
- Step 10 loss: 2.3396
- Step 20 loss: 0.3529
- Step 30 loss: 0.1216
- Step 40 loss: 0.0815
- Step 50 loss: 0.0668
- Final:
  - `global_step`: 50
  - `train_loss`: 0.5925

Artifacts:
- `artifacts/checkpoints/sft_lora_torchrun_50steps/checkpoint-50/`
- `artifacts/checkpoints/sft_lora_torchrun_50steps/final_adapter/`

### E3 - Base vs finetuned model benchmark (held-out action modeling)

Saved result file:
- `eval/model_action_modeling_benchmark_2026-02-15.json`

Benchmark setup:
- Data source: `data/datasets/sft_traces_train.jsonl`
- Held-out slice: 5% split, capped at 64 examples
- Metric: token-level NLL on planner action targets
- Base model: `google/gemma-3-1b-it`
- Finetuned model: base + adapter from E2

Results:
- `base_token_nll`: 4.928242546344861
- `finetuned_token_nll`: 0.07261230361195674
- `relative_improvement_pct`: 98.5266085642272

Interpretation:
- The finetuned adapter learned the planner action format and distribution very strongly on this held-out subset.

## 5) Models trained

Completed:
1. `google/gemma-3-1b-it` + LoRA adapter (smoke)
   - `artifacts/checkpoints/sft_lora_torchrun_smoke/final_adapter`
2. `google/gemma-3-1b-it` + LoRA adapter (50-step run)
   - `artifacts/checkpoints/sft_lora_torchrun_50steps/final_adapter`

Not completed yet:
- DPO training run (datasets are present; run not executed yet).
- End-to-end A/B task evaluation using trained planner in `eval/harness.py`.
- Long SFT run (e.g., 400+ / 4000+ steps).

## 6) Findings

1. Data and eval pipeline is operational end-to-end.
- Synthetic world generation, task synthesis, SFT traces, DPO pairs, rollouts, and deterministic eval outputs are all produced.

2. 4-GPU training on available hardware works.
- Distributed LoRA SFT on 4x A10G ran successfully and produced adapters/checkpoints.

3. Planner action modeling improved significantly after SFT.
- Held-out token NLL dropped ~98.53% vs base model.

4. Current reported task-level metrics are oracle-path, not model A/B.
- `eval/report.json` is useful for environment/harness quality, but it does not yet quantify baseline-vs-finetuned planner behavior in full closed-loop task execution.

5. Hardest area remains resilience under tool failures.
- In oracle eval, tool-failure suite is the weak point:
  - success 57.5%
  - recovery 28.75%

## 7) Risks and gaps

- Potential overfitting risk:
  - The strong NLL gain is on data from the same generated distribution; broader generalization needs additional held-out worlds and real anonymized traces.
- Missing final KPI comparison:
  - No model-driven task success delta yet (base planner vs finetuned planner in the same harness).
- DPO not yet run:
  - Preference optimization and safety/efficiency alignment improvements are pending.

## 8) Recommended next experiments

1. End-to-end A/B eval:
- Wire trained planner into eval harness.
- Compare base vs SFT adapter on:
  - task success
  - safety violations
  - tool-call success
  - recovery rate under tool failures

2. DPO training and re-eval:
- Train on `data/datasets/dpo_pairs_train.jsonl`.
- Re-run A/B to quantify safety and step-efficiency gains.

3. Increase SFT steps and dataset scale:
- Move from 50 steps to 400/4000 steps with checkpointed eval.

4. Add strict held-out world split:
- World-level split for train/eval to reduce leakage and better test policy generalization.

## 9) Repro commands (key)

Environment:
- `scripts/setup_repro_env.sh`

SFT run (4 GPUs):
- `training/hf/run_sft_4gpu.sh`

Eval harness:
- `eval/harness.py`

Saved benchmark:
- `eval/model_action_modeling_benchmark_2026-02-15.json`
