"""Thin re-export of the spread scanner, whose home is the top-level ``scanner/`` folder."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.append(str(_ROOT))

from scanner import *  # noqa: E402,F401,F403
from scanner import __all__  # noqa: E402,F401
