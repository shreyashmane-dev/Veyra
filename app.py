"""Root entry point for running the VEYRA terminal assistant.

Prefer ``python -m veyra`` or the installed ``veyra`` command; this file is
kept for convenience and backward compatibility.

Run with:
    python app.py
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from veyra.app import main

if __name__ == "__main__":
    main()
