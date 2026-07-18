#!/usr/bin/env bash
# Start the CodeForge API server (serves the built UI at the same port).
set -euo pipefail

cd "$(dirname "$0")"

# Use this project's virtual environment by default. Override when needed with
# CODEFORGE_PYTHON=/path/to/python ./run.sh.
PYTHON="${CODEFORGE_PYTHON:-.venv/bin/python}"
PORT="${CODEFORGE_PORT:-8100}"

if [ ! -x "$PYTHON" ]; then
  echo "error: python not found at $PYTHON (set CODEFORGE_PYTHON to override)" >&2
  exit 1
fi

if lsof -i ":$PORT" >/dev/null 2>&1; then
  echo "error: port $PORT is already in use — CodeForge may already be running" >&2
  exit 1
fi

echo "Starting CodeForge on http://localhost:$PORT"
exec "$PYTHON" -c "from codeforge.api.app import main; main()"
