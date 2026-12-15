"""Compatibility bridge for archived return-path experiments."""
from importlib import import_module as _import_module

_module = _import_module("scripts.experiments.archive.261210.return_path_joint_residual")
for _name in dir(_module):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_module, _name)

if __name__ == "__main__":
    _module.main()
