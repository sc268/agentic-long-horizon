#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deployment manifest for vLLM or Triton")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True, help="Path to LoRA/QLoRA adapter or merged checkpoint")
    parser.add_argument("--target", choices=["vllm", "triton"], default="vllm")
    parser.add_argument("--output-dir", default="artifacts/export")
    parser.add_argument("--copy-adapter", action="store_true", help="Copy adapter into output-dir")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter_path = Path(args.adapter)
    resolved_adapter = str(adapter_path)
    if args.copy_adapter:
        dest = out_dir / adapter_path.name
        if adapter_path.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(adapter_path, dest)
        else:
            shutil.copy2(adapter_path, dest)
        resolved_adapter = str(dest)

    manifest = {
        "target": args.target,
        "base_model": args.base_model,
        "adapter_path": resolved_adapter,
        "serve_command": (
            "vllm serve {base} --enable-lora --lora-modules planner={adapter}"
            if args.target == "vllm"
            else "tritonserver --model-repository deploy/triton_model_repo"
        ),
    }

    manifest_path = out_dir / "deployment_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=True, indent=2)

    print(json.dumps({"ok": True, "manifest": str(manifest_path)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
