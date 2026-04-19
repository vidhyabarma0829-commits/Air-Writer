#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 was not found. Install Python 3.11 or 3.12 from https://www.python.org/downloads/macos/ or Homebrew."
  exit 1
fi

python3 -m venv .venv
source .venv/bin/activate
export MPLCONFIGDIR="${TMPDIR:-/tmp}/air-writing-matplotlib"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

echo
echo "Setup complete."
echo "Run the web app with: ./run.sh"
echo "Or run the painter directly with: source .venv/bin/activate && python VirtualPainter.py"
