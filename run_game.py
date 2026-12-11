"""Punto de entrada directo de un solo clic: abre la Sala de Espera Gráfica."""

from __future__ import annotations
import sys
from pathlib import Path

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    root = Path(sys._MEIPASS)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from scenes.lobby import run


if __name__ == "__main__":
    run()
