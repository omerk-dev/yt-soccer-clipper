#!/usr/bin/env bash
# Start the YouTube Clipper app. Works on macOS and Linux.
set -euo pipefail
cd "$(dirname "$0")"

# Create venv on first run.
if [ ! -d ".venv" ]; then
  echo "Setting up virtual environment…"
  python3 -m venv .venv
  ./.venv/bin/pip install --upgrade pip >/dev/null
  ./.venv/bin/pip install -r requirements.txt
fi

# Sanity check for ffmpeg.
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ERROR: ffmpeg is not installed or not on PATH."
  echo "  macOS:  brew install ffmpeg"
  echo "  Ubuntu: sudo apt install ffmpeg"
  exit 1
fi

PORT="${PORT:-8723}"
echo "Starting on http://localhost:${PORT}"
exec ./.venv/bin/uvicorn main:app --app-dir backend --host 0.0.0.0 --port "$PORT"
