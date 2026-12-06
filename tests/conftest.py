"""Projektwurzel auf sys.path, damit die Tests auch ausserhalb von HexaPush/ laufen (pytest HexaPush/tests)."""

import sys
from pathlib import Path

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))
