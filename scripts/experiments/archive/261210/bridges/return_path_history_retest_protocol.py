"""Compatibility import; implementation is archived and not an active experiment."""
import importlib as _importlib
import sys as _sys
_module = _importlib.import_module("scripts.experiments.archive.261210.return_path_history_retest_protocol")
_sys.modules[__name__] = _module
