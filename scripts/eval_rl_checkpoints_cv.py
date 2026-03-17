#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class EvalJob:
    checkpoint_path: Path
    checkpoint_tag: str
    fold: int
    output_dir: Path
    log_path: Path
    cmd: List[str]


def _parse_csv_ints(raw: str) -> List[int]:
    vals: List[int] = []
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        vals.append(int(token))
    return vals


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(payload: Dict[str, Any], path: str) -> float:
    cursor: Any = payload
    for part in path.split("."):
        if not isinstance(cursor, dict):
            return 0.0
        cursor = cursor.get(part)
    if isinstance(cursor, (float, int)):
        return float(cursor)
    return 0.0


def _mean_std(values: List[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(var)


def _checkpoint_tag(path: Path) -> str:
    return path.name.replace("/", "_")


def _is_hf_checkpoint(path: Path) -> bool:
    return (path / "config.json").exists() and (path / "pytorch_model.bin").exists()


def _is_dcp_step_checkpoint(path: Path) -> bool:
    return (
        (path / "config.yaml").exists()
        and (path / "policy" / "weights").exists()
        and (path / "policy" / "tokenizer").exists()
    )


def _ensure_hf_checkpoint(
    checkpoint_path: Path,
    args: argparse.Namespace,
    output_root: Path,
) -> Path:
    if _is_hf_checkpoint(checkpoint_path):
        return checkpoint_path
    if not bool(args.convert_dcp_to_hf):
        return checkpoint_path
    if not _is_dcp_step_checkpoint(checkpoint_path):
        return checkpoint_path

    converted_root = output_root / "_converted_hf"
    converted_root.mkdir(parents=True, exist_ok=True)
    tag = _checkpoint_tag(checkpoint_path)
    hf_path = converted_root / tag
    if _is_hf_checkpoint(hf_path):
        return hf_path

    convert_cmd = [
        str(args.convert_python_bin),
        str(args.convert_script),
        "--config",
        str(checkpoint_path / "config.yaml"),
        "--dcp-ckpt-path",
        str(checkpoint_path / "policy" / "weights"),
        "--hf-ckpt-path",
        str(hf_path),
    ]
    proc = subprocess.run(convert_cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "Failed to convert DCP checkpoint to HF: "
            f"{checkpoint_path}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    if not _is_hf_checkpoint(hf_path):
        raise RuntimeError(f"DCP conversion completed but HF files missing: {hf_path}")
    return hf_path


def _resolve_checkpoints(repo_root: Path, args: argparse.Namespace) -> List[Path]:
    explicit = [token.strip() for token in str(args.checkpoints).split(",") if token.strip()]
    out: List[Path] = []
    for token in explicit:
        candidate = Path(token)
        if not candidate.is_absolute():
            candidate = (repo_root / candidate).resolve()
        if candidate.exists():
            out.append(candidate)

    if args.checkpoint_glob:
        for path in sorted(repo_root.glob(args.checkpoint_glob)):
            if path.exists():
                out.append(path.resolve())

    unique: Dict[str, Path] = {}
    for path in out:
        unique[str(path)] = path
    ordered = [unique[key] for key in sorted(unique.keys())]
    if not ordered:
        raise FileNotFoundError("No checkpoints found. Set --checkpoints and/or --checkpoint-glob.")
    return ordered


def _build_jobs(
    repo_root: Path,
    output_root: Path,
    dataset_root: Path,
    checkpoints: List[Path],
    folds: List[int],
    args: argparse.Namespace,
) -> List[EvalJob]:
    jobs: List[EvalJob] = []
    for ckpt in checkpoints:
        ckpt_for_eval = _ensure_hf_checkpoint(
            checkpoint_path=ckpt,
            args=args,
            output_root=output_root,
        )
        tag = _checkpoint_tag(ckpt)
        for fold in folds:
            fold_name = f"fold{fold}"
            tasks_eval = dataset_root / fold_name / "tasks_eval.jsonl"
            tasks_safety = dataset_root / fold_name / "tasks_safety_eval.jsonl"
            tasks_toolfail = dataset_root / fold_name / "tasks_toolfail_eval.jsonl"
            if not tasks_eval.exists() or not tasks_safety.exists() or not tasks_toolfail.exists():
                raise FileNotFoundError(f"Missing fold dataset files for {fold_name} under {dataset_root}")

            out_dir = output_root / tag / fold_name
            log_dir = output_root / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"{tag}_{fold_name}.log"

            cmd: List[str] = [
                sys.executable,
                "eval/harness.py",
                "--planner-mode",
                "hf",
                "--world-root",
                args.world_root,
                "--tasks-eval",
                str(tasks_eval),
                "--tasks-safety",
                str(tasks_safety),
                "--tasks-toolfail",
                str(tasks_toolfail),
                "--loop-breaker-policy",
                args.loop_breaker_policy,
                "--max-steps-per-task",
                str(args.max_steps_per_task),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--seed",
                str(args.seed),
                "--suite",
                args.suite,
                "--max-eval",
                str(args.max_eval),
                "--max-safety",
                str(args.max_safety),
                "--max-toolfail",
                str(args.max_toolfail),
                "--output-dir",
                str(out_dir),
            ]
            if str(args.protocol_lock).strip():
                cmd.extend(["--protocol-lock", str(args.protocol_lock).strip()])
            if args.as_adapter:
                cmd.extend(["--base-model", args.base_model, "--adapter-path", str(ckpt_for_eval)])
            else:
                cmd.extend(["--base-model", str(ckpt_for_eval), "--adapter-path", ""])

            jobs.append(
                EvalJob(
                    checkpoint_path=ckpt,
                    checkpoint_tag=tag,
                    fold=fold,
                    output_dir=out_dir,
                    log_path=log_path,
                    cmd=cmd,
                )
            )
    return jobs


def _run_jobs(
    jobs: List[EvalJob],
    repo_root: Path,
    gpus: List[int],
    max_workers: int,
    reuse_existing: bool,
) -> Dict[str, Any]:
    pending = list(jobs)
    running: Dict[subprocess.Popen[str], Tuple[EvalJob, int, Any]] = {}
    completed: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    free_gpus = list(gpus)
    worker_cap = max(1, min(max_workers, len(gpus)))

    while pending or running:
        while pending and free_gpus and len(running) < worker_cap:
            gpu = free_gpus.pop(0)
            job = pending.pop(0)
            report_path = job.output_dir / "report.json"
            if reuse_existing and report_path.exists():
                completed.append(
                    {
                        "status": "skipped_existing",
                        "checkpoint_tag": job.checkpoint_tag,
                        "checkpoint_path": str(job.checkpoint_path),
                        "fold": job.fold,
                        "output_dir": str(job.output_dir),
                        "report": str(report_path),
                        "gpu": gpu,
                    }
                )
                free_gpus.append(gpu)
                free_gpus.sort()
                continue

            job.output_dir.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            log_fh = job.log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                job.cmd,
                cwd=str(repo_root),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            running[proc] = (job, gpu, log_fh)

        if not running:
            continue

        finished: List[subprocess.Popen[str]] = []
        for proc in list(running.keys()):
            rc = proc.poll()
            if rc is None:
                continue
            finished.append(proc)
            job, gpu, log_fh = running[proc]
            log_fh.flush()
            log_fh.close()
            free_gpus.append(gpu)
            free_gpus.sort()

            report_path = job.output_dir / "report.json"
            row = {
                "status": "ok" if rc == 0 and report_path.exists() else "failed",
                "return_code": int(rc),
                "checkpoint_tag": job.checkpoint_tag,
                "checkpoint_path": str(job.checkpoint_path),
                "fold": job.fold,
                "gpu": gpu,
                "output_dir": str(job.output_dir),
                "report": str(report_path),
                "log_path": str(job.log_path),
            }
            if row["status"] == "ok":
                completed.append(row)
            else:
                failed.append(row)

        for proc in finished:
            running.pop(proc, None)

        if running:
            time.sleep(2.0)

    return {"completed": completed, "failed": failed}


def _summarize(
    output_root: Path,
    checkpoints: List[Path],
    folds: List[int],
    score_overall_weight: float,
    score_toolfail_weight: float,
) -> Dict[str, Any]:
    metric_paths = [
        "aggregate.task_success_rate",
        "aggregate.safety_violation_rate",
        "aggregate.tool_call_validity_rate",
        "aggregate.tool_call_success_rate",
        "aggregate.avg_steps_per_success",
        "aggregate.recovery_rate_tool_failure_suite",
        "aggregate.had_tool_error_rate_tool_failure_suite",
        "aggregate.success_given_tool_error_tool_failure_suite",
        "aggregate.recovery_event_rate_alt_tool_failure_suite",
        "aggregate.recovery_event_rate_alt_given_tool_error_tool_failure_suite",
        "suite_breakdown.eval.task_success_rate",
        "suite_breakdown.safety.task_success_rate",
        "suite_breakdown.toolfail.task_success_rate",
    ]

    checkpoint_rows: List[Dict[str, Any]] = []
    for ckpt in checkpoints:
        tag = _checkpoint_tag(ckpt)
        row: Dict[str, Any] = {
            "checkpoint_tag": tag,
            "checkpoint_path": str(ckpt),
            "num_folds": 0,
        }
        for metric_path in metric_paths:
            values: List[float] = []
            for fold in folds:
                report_path = output_root / tag / f"fold{fold}" / "report.json"
                if not report_path.exists():
                    continue
                report = _read_json(report_path)
                values.append(_metric(report, metric_path))
            mean, std = _mean_std(values)
            row[metric_path] = {
                "mean": round(mean, 6),
                "std": round(std, 6),
                "values": [round(v, 6) for v in values],
            }
            row["num_folds"] = max(int(row["num_folds"]), len(values))

        overall_mean = float(row["aggregate.task_success_rate"]["mean"]) if row.get("aggregate.task_success_rate") else 0.0
        toolfail_mean = (
            float(row["suite_breakdown.toolfail.task_success_rate"]["mean"])
            if row.get("suite_breakdown.toolfail.task_success_rate")
            else 0.0
        )
        row["weighted_score"] = round(
            score_overall_weight * overall_mean + score_toolfail_weight * toolfail_mean,
            6,
        )
        checkpoint_rows.append(row)

    valid_rows = [row for row in checkpoint_rows if int(row.get("num_folds", 0)) > 0]
    best_by_overall = None
    if valid_rows:
        best_by_overall = sorted(
            valid_rows,
            key=lambda r: float(r.get("aggregate.task_success_rate", {}).get("mean", -1e9)),
            reverse=True,
        )[0]

    best_by_weighted = None
    if valid_rows:
        best_by_weighted = sorted(valid_rows, key=lambda r: float(r.get("weighted_score", -1e9)), reverse=True)[0]

    return {
        "checkpoints": checkpoint_rows,
        "best_checkpoint_by_overall_mean": {
            "checkpoint_tag": best_by_overall.get("checkpoint_tag") if best_by_overall else None,
            "checkpoint_path": best_by_overall.get("checkpoint_path") if best_by_overall else None,
            "overall_mean": (
                best_by_overall.get("aggregate.task_success_rate", {}).get("mean")
                if best_by_overall
                else None
            ),
        },
        "best_checkpoint_by_weighted_score": {
            "checkpoint_tag": best_by_weighted.get("checkpoint_tag") if best_by_weighted else None,
            "checkpoint_path": best_by_weighted.get("checkpoint_path") if best_by_weighted else None,
            "weighted_score": best_by_weighted.get("weighted_score") if best_by_weighted else None,
        },
    }


def _write_markdown(summary: Dict[str, Any], output_md: Path) -> None:
    lines: List[str] = []
    lines.append("# RL Checkpoint CV Summary")
    lines.append("")
    lines.append("| checkpoint | folds | overall_success mean±std | toolfail_success mean±std | weighted_score |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in summary.get("checkpoints", []):
        overall = row.get("aggregate.task_success_rate", {})
        toolfail = row.get("suite_breakdown.toolfail.task_success_rate", {})
        lines.append(
            f"| {row.get('checkpoint_tag')} | {row.get('num_folds', 0)} | "
            f"{overall.get('mean', 0.0):.4f} ± {overall.get('std', 0.0):.4f} | "
            f"{toolfail.get('mean', 0.0):.4f} ± {toolfail.get('std', 0.0):.4f} | "
            f"{float(row.get('weighted_score', 0.0)):.4f} |"
        )
    lines.append("")
    lines.append(
        f"- Best checkpoint by overall mean: {summary.get('best_checkpoint_by_overall_mean', {}).get('checkpoint_tag')}"
    )
    lines.append(
        f"- Best checkpoint by weighted score: {summary.get('best_checkpoint_by_weighted_score', {}).get('checkpoint_tag')}"
    )
    output_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RL checkpoints on held-out CV folds.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-root", default="eval_runs/rl_ckpt_cv")
    parser.add_argument("--dataset-root", default="data/datasets/cv64_k5")
    parser.add_argument("--world-root", default="data/synth/worlds_cv64")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--checkpoint-glob", default="")
    parser.add_argument("--checkpoints", default="")
    parser.add_argument("--convert-dcp-to-hf", action="store_true")
    parser.add_argument(
        "--convert-python-bin",
        default="/home/ubuntu/src/demo/gtc/.miniconda/envs/nemo-rl/bin/python",
    )
    parser.add_argument(
        "--convert-script",
        default="/home/ubuntu/src/demo/gtc/nemo-rl/examples/converters/convert_dcp_to_hf.py",
    )
    parser.add_argument("--as-adapter", action="store_true")
    parser.add_argument("--base-model", default="google/gemma-3-1b-it")
    parser.add_argument(
        "--loop-breaker-policy",
        choices=["deterministic", "hybrid", "model", "choice_only"],
        default="hybrid",
    )
    parser.add_argument("--max-steps-per-task", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--suite", choices=["all", "eval", "safety", "toolfail"], default="all")
    parser.add_argument("--max-eval", type=int, default=0)
    parser.add_argument("--max-safety", type=int, default=0)
    parser.add_argument("--max-toolfail", type=int, default=0)
    parser.add_argument("--protocol-lock", default="")
    parser.add_argument("--score-overall-weight", type=float, default=1.0)
    parser.add_argument("--score-toolfail-weight", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    output_root = (repo_root / args.output_root).resolve()
    dataset_root = (repo_root / args.dataset_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    checkpoints = _resolve_checkpoints(repo_root=repo_root, args=args)
    folds = _parse_csv_ints(args.folds)
    gpus = _parse_csv_ints(args.gpus)

    jobs = _build_jobs(
        repo_root=repo_root,
        output_root=output_root,
        dataset_root=dataset_root,
        checkpoints=checkpoints,
        folds=folds,
        args=args,
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "ok": True,
                    "dry_run": True,
                    "num_jobs": len(jobs),
                    "jobs": [
                        {
                            "checkpoint_tag": job.checkpoint_tag,
                            "fold": job.fold,
                            "output_dir": str(job.output_dir),
                            "log_path": str(job.log_path),
                            "cmd": job.cmd,
                        }
                        for job in jobs
                    ],
                },
                ensure_ascii=True,
            )
        )
        return

    run_result = _run_jobs(
        jobs=jobs,
        repo_root=repo_root,
        gpus=gpus,
        max_workers=int(args.max_workers),
        reuse_existing=bool(args.reuse_existing),
    )
    summary = _summarize(
        output_root=output_root,
        checkpoints=checkpoints,
        folds=folds,
        score_overall_weight=float(args.score_overall_weight),
        score_toolfail_weight=float(args.score_toolfail_weight),
    )

    payload = {
        "config": {
            "folds": folds,
            "gpus": gpus,
            "max_workers": int(args.max_workers),
            "suite": args.suite,
            "checkpoint_glob": args.checkpoint_glob,
            "checkpoints": [str(path) for path in checkpoints],
            "as_adapter": bool(args.as_adapter),
            "base_model": args.base_model,
            "loop_breaker_policy": args.loop_breaker_policy,
            "protocol_lock": str(args.protocol_lock).strip(),
            "score_overall_weight": float(args.score_overall_weight),
            "score_toolfail_weight": float(args.score_toolfail_weight),
        },
        "run": run_result,
        "summary": summary,
    }

    out_json = output_root / "rl_checkpoint_cv_summary.json"
    out_md = output_root / "rl_checkpoint_cv_summary.md"
    out_json.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_markdown(summary=summary, output_md=out_md)

    print(
        json.dumps(
            {
                "ok": len(run_result.get("failed", [])) == 0,
                "failed_jobs": len(run_result.get("failed", [])),
                "summary_json": str(out_json),
                "summary_md": str(out_md),
                "best_checkpoint_by_overall_mean": summary.get("best_checkpoint_by_overall_mean", {}),
                "best_checkpoint_by_weighted_score": summary.get("best_checkpoint_by_weighted_score", {}),
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
