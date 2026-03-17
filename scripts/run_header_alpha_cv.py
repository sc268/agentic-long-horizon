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
    fold: int
    alpha: float
    output_dir: Path
    log_path: Path
    cmd: List[str]


def _parse_csv_ints(raw: str) -> List[int]:
    values: List[int] = []
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        values.append(int(token))
    return values


def _parse_csv_floats(raw: str) -> List[float]:
    values: List[float] = []
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        values.append(float(token))
    return values


def _alpha_tag(alpha: float) -> str:
    sign = "m" if alpha < 0 else ""
    value = abs(alpha)
    major = int(math.floor(value))
    minor = int(round((value - major) * 100))
    return f"a{sign}{major}p{minor:02d}"


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(payload: Dict[str, Any], path: str) -> float:
    cursor: Any = payload
    for part in path.split("."):
        if not isinstance(cursor, dict):
            return 0.0
        cursor = cursor.get(part)
    if isinstance(cursor, (int, float)):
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


def _build_jobs(
    repo_root: Path,
    output_root: Path,
    dataset_root: Path,
    folds: List[int],
    alphas: List[float],
    args: argparse.Namespace,
) -> List[EvalJob]:
    jobs: List[EvalJob] = []
    for alpha in alphas:
        a_tag = _alpha_tag(alpha)
        for fold in folds:
            fold_name = f"fold{fold}"
            tasks_eval = dataset_root / fold_name / "tasks_eval.jsonl"
            tasks_safety = dataset_root / fold_name / "tasks_safety_eval.jsonl"
            tasks_toolfail = dataset_root / fold_name / "tasks_toolfail_eval.jsonl"
            if not tasks_eval.exists():
                raise FileNotFoundError(f"Missing eval tasks for {fold_name}: {tasks_eval}")
            if not tasks_safety.exists():
                raise FileNotFoundError(f"Missing safety tasks for {fold_name}: {tasks_safety}")
            if not tasks_toolfail.exists():
                raise FileNotFoundError(f"Missing toolfail tasks for {fold_name}: {tasks_toolfail}")

            out_dir = output_root / f"alpha_{a_tag}" / fold_name
            log_dir = output_root / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"alpha_{a_tag}_{fold_name}.log"

            cmd = [
                sys.executable,
                "eval/harness.py",
                "--planner-mode",
                "hf",
                "--base-model",
                args.base_model,
                "--header-adapter-path",
                args.header_adapter_path,
                "--args-adapter-path",
                args.args_adapter_path,
                "--header-lora-scale",
                f"{alpha}",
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

            jobs.append(
                EvalJob(
                    fold=fold,
                    alpha=alpha,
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
                        "fold": job.fold,
                        "alpha": job.alpha,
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
                "fold": job.fold,
                "alpha": job.alpha,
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

    return {
        "completed": completed,
        "failed": failed,
    }


def _summarize(
    output_root: Path,
    folds: List[int],
    alphas: List[float],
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
        "suite_breakdown.eval.task_success_rate",
        "suite_breakdown.safety.task_success_rate",
        "suite_breakdown.toolfail.task_success_rate",
    ]

    rows: List[Dict[str, Any]] = []
    alpha_summary: List[Dict[str, Any]] = []
    best_alpha_per_fold: Dict[str, Dict[str, float]] = {}

    for fold in folds:
        best: Optional[Tuple[float, float]] = None
        for alpha in alphas:
            tag = _alpha_tag(alpha)
            report_path = output_root / f"alpha_{tag}" / f"fold{fold}" / "report.json"
            if not report_path.exists():
                continue
            report = _read_json(report_path)
            overall = _metric(report, "aggregate.task_success_rate")
            toolfail = _metric(report, "suite_breakdown.toolfail.task_success_rate")
            weighted = score_overall_weight * overall + score_toolfail_weight * toolfail
            rows.append(
                {
                    "fold": fold,
                    "alpha": alpha,
                    "alpha_tag": tag,
                    "report_path": str(report_path),
                    "overall_task_success_rate": overall,
                    "suite_eval_task_success_rate": _metric(report, "suite_breakdown.eval.task_success_rate"),
                    "suite_safety_task_success_rate": _metric(report, "suite_breakdown.safety.task_success_rate"),
                    "suite_toolfail_task_success_rate": toolfail,
                    "weighted_score": weighted,
                }
            )
            if best is None or weighted > best[1]:
                best = (alpha, weighted)
        if best is not None:
            best_alpha_per_fold[f"fold{fold}"] = {
                "alpha": best[0],
                "weighted_score": best[1],
            }

    by_alpha: Dict[float, List[Dict[str, Any]]] = {}
    for row in rows:
        by_alpha.setdefault(float(row["alpha"]), []).append(row)

    for alpha in alphas:
        row_set = by_alpha.get(float(alpha), [])
        summary_row: Dict[str, Any] = {
            "alpha": alpha,
            "alpha_tag": _alpha_tag(alpha),
            "num_folds": len(row_set),
        }
        for metric_path in metric_paths:
            values: List[float] = []
            for fold in folds:
                report_path = output_root / f"alpha_{_alpha_tag(alpha)}" / f"fold{fold}" / "report.json"
                if not report_path.exists():
                    continue
                report = _read_json(report_path)
                values.append(_metric(report, metric_path))
            mean, std = _mean_std(values)
            summary_row[metric_path] = {
                "mean": round(mean, 6),
                "std": round(std, 6),
                "values": [round(v, 6) for v in values],
            }
        overall_mean = summary_row["aggregate.task_success_rate"]["mean"] if summary_row.get("aggregate.task_success_rate") else 0.0
        toolfail_mean = (
            summary_row["suite_breakdown.toolfail.task_success_rate"]["mean"]
            if summary_row.get("suite_breakdown.toolfail.task_success_rate")
            else 0.0
        )
        summary_row["weighted_score"] = round(
            score_overall_weight * float(overall_mean) + score_toolfail_weight * float(toolfail_mean),
            6,
        )
        alpha_summary.append(summary_row)

    ready = [row for row in alpha_summary if int(row.get("num_folds", 0)) > 0]
    best_by_overall = None
    if ready:
        best_by_overall = sorted(
            ready,
            key=lambda r: float(r.get("aggregate.task_success_rate", {}).get("mean", -1e9)),
            reverse=True,
        )[0]

    best_by_weighted = None
    if ready:
        best_by_weighted = sorted(ready, key=lambda r: float(r.get("weighted_score", -1e9)), reverse=True)[0]

    return {
        "rows": rows,
        "alpha_summary": alpha_summary,
        "best_alpha_per_fold": best_alpha_per_fold,
        "best_alpha_by_overall_mean": {
            "alpha": best_by_overall.get("alpha") if best_by_overall else None,
            "overall_mean": (
                best_by_overall.get("aggregate.task_success_rate", {}).get("mean")
                if best_by_overall
                else None
            ),
        },
        "best_alpha_by_weighted_score": {
            "alpha": best_by_weighted.get("alpha") if best_by_weighted else None,
            "weighted_score": best_by_weighted.get("weighted_score") if best_by_weighted else None,
        },
    }


def _write_markdown(summary: Dict[str, Any], output_md: Path) -> None:
    lines: List[str] = []
    lines.append("# Header Alpha CV Summary")
    lines.append("")
    lines.append("| alpha | folds | overall_success mean±std | toolfail_success mean±std | weighted_score |")
    lines.append("|---:|---:|---:|---:|---:|")
    for row in sorted(summary.get("alpha_summary", []), key=lambda r: float(r.get("alpha", 0.0))):
        overall = row.get("aggregate.task_success_rate", {})
        toolfail = row.get("suite_breakdown.toolfail.task_success_rate", {})
        lines.append(
            f"| {row.get('alpha')} | {row.get('num_folds', 0)} | "
            f"{overall.get('mean', 0.0):.4f} ± {overall.get('std', 0.0):.4f} | "
            f"{toolfail.get('mean', 0.0):.4f} ± {toolfail.get('std', 0.0):.4f} | "
            f"{float(row.get('weighted_score', 0.0)):.4f} |"
        )
    lines.append("")
    lines.append(
        f"- Best alpha by overall mean: {summary.get('best_alpha_by_overall_mean', {}).get('alpha')}"
    )
    lines.append(
        f"- Best alpha by weighted score: {summary.get('best_alpha_by_weighted_score', {}).get('alpha')}"
    )
    output_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run header LoRA alpha sweep across CV folds and summarize.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-root", default="eval_runs/header_alpha_cv")
    parser.add_argument("--dataset-root", default="data/datasets/cv64_k5")
    parser.add_argument("--world-root", default="data/synth/worlds_cv64")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--alphas", default="0.0,0.1,0.2,0.25,0.3,0.4,0.5")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--base-model", default="google/gemma-3-1b-it")
    parser.add_argument(
        "--header-adapter-path",
        default="artifacts/checkpoints/sft_lora_torchrun_50steps/final_adapter",
    )
    parser.add_argument("--args-adapter-path", default="")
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
    parser.add_argument("--score-overall-weight", type=float, default=1.0)
    parser.add_argument("--score-toolfail-weight", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    output_root = (repo_root / args.output_root).resolve()
    dataset_root = (repo_root / args.dataset_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    folds = _parse_csv_ints(args.folds)
    alphas = _parse_csv_floats(args.alphas)
    gpus = _parse_csv_ints(args.gpus)

    jobs = _build_jobs(
        repo_root=repo_root,
        output_root=output_root,
        dataset_root=dataset_root,
        folds=folds,
        alphas=alphas,
        args=args,
    )

    if args.dry_run:
        payload = {
            "ok": True,
            "dry_run": True,
            "num_jobs": len(jobs),
            "jobs": [
                {
                    "fold": j.fold,
                    "alpha": j.alpha,
                    "output_dir": str(j.output_dir),
                    "log_path": str(j.log_path),
                    "cmd": j.cmd,
                }
                for j in jobs
            ],
        }
        print(json.dumps(payload, ensure_ascii=True))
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
        folds=folds,
        alphas=alphas,
        score_overall_weight=float(args.score_overall_weight),
        score_toolfail_weight=float(args.score_toolfail_weight),
    )

    payload = {
        "config": {
            "folds": folds,
            "alphas": alphas,
            "gpus": gpus,
            "max_workers": int(args.max_workers),
            "suite": args.suite,
            "base_model": args.base_model,
            "header_adapter_path": args.header_adapter_path,
            "args_adapter_path": args.args_adapter_path,
            "loop_breaker_policy": args.loop_breaker_policy,
            "score_overall_weight": float(args.score_overall_weight),
            "score_toolfail_weight": float(args.score_toolfail_weight),
        },
        "run": run_result,
        "summary": summary,
    }

    out_json = output_root / "header_alpha_cv_summary.json"
    out_md = output_root / "header_alpha_cv_summary.md"
    out_json.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_markdown(summary=summary, output_md=out_md)

    print(
        json.dumps(
            {
                "ok": len(run_result.get("failed", [])) == 0,
                "failed_jobs": len(run_result.get("failed", [])),
                "summary_json": str(out_json),
                "summary_md": str(out_md),
                "best_alpha_by_overall_mean": summary.get("best_alpha_by_overall_mean", {}),
                "best_alpha_by_weighted_score": summary.get("best_alpha_by_weighted_score", {}),
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
