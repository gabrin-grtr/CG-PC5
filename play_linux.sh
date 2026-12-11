#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -x "./dist/TresVocesUnPuma/TresVocesUnPuma" ]; then
    exec "./dist/TresVocesUnPuma/TresVocesUnPuma" "$@"
fi

if python3 -c "import pygame, OpenGL, numpy" 2>/dev/null; then
    exec python3 run_game.py "$@"
fi

if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r requirements.txt
fi
exec .venv/bin/python run_game.py "$@"
