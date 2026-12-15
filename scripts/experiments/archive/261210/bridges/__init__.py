"""Experiment entry points plus import compatibility for archived dependencies."""
from __future__ import annotations

import importlib.abc
import importlib.util
from pathlib import Path

_ARCHIVE_ROOT = Path(__file__).resolve().parent / "archive"


class _ArchivedModuleFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        prefix = f"{__name__}."
        if not fullname.startswith(prefix):
            return None
        module = fullname[len(prefix):]
        if "." in module:
            return None
        for archive in sorted(_ARCHIVE_ROOT.iterdir(), reverse=True):
            candidate = archive / f"{module}.py"
            if candidate.is_file():
                return importlib.util.spec_from_file_location(fullname, candidate)
        return None


import sys

sys.meta_path.insert(0, _ArchivedModuleFinder())
