#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python3 -m pip install --user --upgrade pyinstaller
python3 -m PyInstaller --noconfirm --clean --windowed --name TresVocesUnPuma \
    --add-data "assets:assets" \
    --add-data "src/shaders:src/shaders" \
    run_game.py

echo "Ejecutable Linux generado en: dist/TresVocesUnPuma/TresVocesUnPuma"
