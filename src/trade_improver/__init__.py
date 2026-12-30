"""Trade Improver: adjust a base trading signal using historical analogues."""

__version__ = "0.1.0"

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.append(_ROOT)
