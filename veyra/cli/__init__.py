from __future__ import annotations

__all__ = ["main"]


def main(*args, **kwargs):
    """Lazy import avoids runpy warning for ``python -m veyra.cli.main``."""
    from .main import main as _main

    return _main(*args, **kwargs)
