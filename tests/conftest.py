"""Rend le package `evaluations` (situé dans backend/app) importable par pytest."""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "backend" / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
