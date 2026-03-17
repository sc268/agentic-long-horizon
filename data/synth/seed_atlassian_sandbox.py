#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.local_sandbox import LocalSandboxStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed local Atlassian sandbox DB from generated world")
    parser.add_argument("--world", default="data/synth/world.json")
    parser.add_argument("--sandbox-db", default="data/synth/sandbox_db.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    world_path = Path(args.world)
    if not world_path.exists():
        raise SystemExit(f"World file not found: {world_path}")

    with world_path.open("r", encoding="utf-8") as f:
        world = json.load(f)

    sandbox_path = Path(args.sandbox_db)
    if sandbox_path.exists() and not args.overwrite:
        raise SystemExit(
            f"Sandbox DB already exists at {sandbox_path}. Use --overwrite to replace it."
        )

    store = LocalSandboxStore(str(sandbox_path))
    store.upsert_world(world)

    print(
        json.dumps(
            {
                "ok": True,
                "sandbox_db": str(sandbox_path),
                "issues": len(world.get("jira", {}).get("issues", [])),
                "pages": len(world.get("confluence", {}).get("pages", [])),
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
