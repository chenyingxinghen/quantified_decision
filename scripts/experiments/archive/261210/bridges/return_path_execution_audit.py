"""Compatibility bridge for the archived isolated-engine audit fixture."""
from pathlib import Path
import runpy
import sys

_ROOT = Path(__file__).resolve().parents[2]
_ORIGINAL = _ROOT.with_name("quantified_decision")
if _ORIGINAL.is_dir():
    sys.path.insert(0, str(_ORIGINAL))
_ARCHIVE = Path(__file__).resolve().parent / "archive" / "261210" / "return_path_execution_audit.py"
globals().update(runpy.run_path(str(_ARCHIVE)))
