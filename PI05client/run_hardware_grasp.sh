#!/usr/bin/env bash
# Linux equivalent of the Windows remote-client launch.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo "Missing $ROOT/.venv. Create it with: uv venv --python 3.12 .venv && see README." >&2
  exit 1
fi
export PYTHONPATH="$ROOT/lerobot-source/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$ROOT/.venv/bin/python" -u "$ROOT/run_hardware_grasp.py" "$@"
