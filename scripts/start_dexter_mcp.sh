#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ -n "${PYTHON:-}" ] && [ -x "$PYTHON" ]; then
  PY="$PYTHON"
elif [ -x "$REPO_ROOT/.venv/bin/python" ]; then
  PY="$REPO_ROOT/.venv/bin/python"
elif [ -x "$REPO_ROOT/.venv-mlx/bin/python" ]; then
  PY="$REPO_ROOT/.venv-mlx/bin/python"
else
  PY="python3"
fi

exec "$PY" "$REPO_ROOT/scripts/dexter_mcp.py" --bin "$REPO_ROOT/faster_dexter" "$@"
