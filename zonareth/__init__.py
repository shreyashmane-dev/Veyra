"""Legacy compatibility shim for the former ZONARETH package name.

ZONARETH was an earlier name for the same project. The canonical package is
``veyra``; importing ``zonareth.<module>`` now resolves to ``veyra.<module>``.
No duplicate implementation lives here.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys

import veyra as _veyra

__version__ = _veyra.__version__
__all__ = ["__version__"]


class _VeyraAliasLoader(importlib.abc.Loader):
    def __init__(self, mapped: str) -> None:
        self.mapped = mapped

    def create_module(self, spec):  # type: ignore[no-untyped-def]
        return None

    def exec_module(self, module) -> None:  # type: ignore[no-untyped-def]
        target = importlib.import_module(self.mapped)
        skip = {"__name__", "__loader__", "__package__", "__spec__", "__file__", "__path__"}
        for key, value in vars(target).items():
            if key not in skip:
                setattr(module, key, value)


class _VeyraAliasFinder(importlib.abc.MetaPathFinder):
    prefix = "zonareth."

    def find_spec(self, fullname, path=None, target=None):  # type: ignore[no-untyped-def]
        if not fullname.startswith(self.prefix):
            return None
        # The small legacy wrapper in this directory loads from disk; every
        # other submodule is aliased directly to the canonical implementation.
        if fullname == "zonareth.app":
            return None
        mapped = "veyra." + fullname[len(self.prefix) :]
        try:
            target_spec = importlib.util.find_spec(mapped)
        except (ImportError, ValueError):
            return None
        if target_spec is None:
            return None
        is_package = target_spec.submodule_search_locations is not None
        spec = importlib.util.spec_from_loader(
            fullname,
            _VeyraAliasLoader(mapped),
            origin=getattr(target_spec, "origin", None),
            is_package=is_package,
        )
        if spec is not None and is_package:
            spec.submodule_search_locations = list(target_spec.submodule_search_locations)
        return spec


if not any(isinstance(f, _VeyraAliasFinder) for f in sys.meta_path):
    # Placed before the default path finder so package submodules are aliased
    # to the canonical implementations instead of being re-executed from the
    # alias package's inherited search path.
    sys.meta_path.insert(0, _VeyraAliasFinder())
