"""Test discovery configuration for direct execution without package installation.

This file adds the src-layout package root to Python's import path so deterministic
unit tests remain runnable before an editable project install is performed.
"""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
