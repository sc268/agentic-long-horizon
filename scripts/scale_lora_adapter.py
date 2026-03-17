#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict

from safetensors.torch import load_file, save_file


def _copy_non_weight_files(src_dir: Path, dst_dir: Path) -> None:
    for path in src_dir.iterdir():
        if path.name == "adapter_model.safetensors":
            continue
        target = dst_dir / path.name
        if path.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(path, target)
        else:
            shutil.copy2(path, target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a LoRA adapter with baked-in scaling.")
    parser.add_argument("--input-adapter-dir", required=True)
    parser.add_argument("--output-adapter-dir", required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    src_dir = Path(args.input_adapter_dir).resolve()
    dst_dir = Path(args.output_adapter_dir).resolve()
    alpha = float(args.alpha)

    if not src_dir.exists():
        raise FileNotFoundError(f"Input adapter directory does not exist: {src_dir}")
    src_weights = src_dir / "adapter_model.safetensors"
    if not src_weights.exists():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {src_dir}")

    if dst_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {dst_dir}. Use --overwrite to replace it."
            )
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    state = load_file(str(src_weights))
    scaled_state: Dict[str, object] = {}
    scaled_keys = 0
    for key, tensor in state.items():
        if ".lora_B." in key:
            scaled_state[key] = tensor * alpha
            scaled_keys += 1
        else:
            scaled_state[key] = tensor

    save_file(
        scaled_state,  # type: ignore[arg-type]
        str(dst_dir / "adapter_model.safetensors"),
        metadata={
            "scaled_from": str(src_dir),
            "alpha": f"{alpha}",
            "method": "multiply_lora_B_weights",
            "scaled_keys": str(scaled_keys),
        },
    )
    _copy_non_weight_files(src_dir=src_dir, dst_dir=dst_dir)

    metadata = {
        "ok": True,
        "input_adapter_dir": str(src_dir),
        "output_adapter_dir": str(dst_dir),
        "alpha": alpha,
        "scaled_keys": scaled_keys,
        "weight_file": str(dst_dir / "adapter_model.safetensors"),
    }
    (dst_dir / "scale_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=True))


if __name__ == "__main__":
    main()
