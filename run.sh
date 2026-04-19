#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ -d ".venv" ]; then
  source .venv/bin/activate
  PYTHON_BIN="python"
else
  echo "Virtual environment not found; using system python3. Run ./setup_macos.sh to create an isolated environment."
  PYTHON_BIN="python3"
fi

export MPLCONFIGDIR="${TMPDIR:-/tmp}/air-writing-matplotlib"
"$PYTHON_BIN" app.py
