"""Make `import uiscope` work without an install.

`uv sync` installs the project itself, so this is redundant under `uv run
pytest`. It is here so a bare `pytest` in a venv that only has the third-party
dependencies still collects.
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
