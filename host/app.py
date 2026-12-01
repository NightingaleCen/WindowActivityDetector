"""Thin launcher for Window Activity Detector Studio.

Run from the repository root:
    uv run python host/app.py
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from host.ui.app import main

if __name__ == "__main__":
    raise SystemExit(main())
