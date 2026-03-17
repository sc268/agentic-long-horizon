#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
WORLD="${WORLD:-data/synth/world.json}"
SANDBOX_DB="${SANDBOX_DB:-data/synth/sandbox_db.json}"
CONFIRMATION_TOKEN="${CONFIRMATION_TOKEN:-CONFIRM}"

python3 scripts/serve_agent.py \
  --host "$HOST" \
  --port "$PORT" \
  --world "$WORLD" \
  --sandbox-db "$SANDBOX_DB" \
  --confirmation-token "$CONFIRMATION_TOKEN"
