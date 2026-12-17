"""Deprecated console-scripts entry points for legacy
``nema_*`` commands.

Each shim warns once, then forwards to the callable of its
``chameleoniq_*`` replacement. Targets are imported lazily so a shim
costs nothing until it is actually invoked.

Remove this module (and the matching ``[project.scripts]`` entries in pyproject.toml)
once the legacy commands are no longer needed.
"""

from __future__ import annotations

import os
import sys
from importlib import import_module
from typing import Any, Callable

_REMOVAL_VERSION = "4.0.0"

_YELLOW_BOLD = "\033[1;33m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def _use_color() -> bool:
    """Color only on real terminal, and honour NO_COLOR / FORCE_COLOR."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if not (hasattr(sys.stdout, "isatty") and sys.stdout.isatty()):
        return False
    if os.name == "nt":
        os.system("")
    return True


def _warn(old: str, new: str) -> None:
    if _use_color():
        msg = (
            f"{_YELLOW_BOLD}WARNING:{_RESET}{_YELLOW_BOLD} '{old}' is deprecated "
            f"and will be removed in {_REMOVAL_VERSION}.{_RESET}\n"
            f"{_YELLOW_BOLD}         Use {_RESET}{_BOLD}'{new}'{_RESET}"
            f"{_YELLOW_BOLD} instead.{_RESET}\n"
        )
    else:
        msg = (
            f"WARNING: '{old}' is deprecated and will be removed in "
            f"{_REMOVAL_VERSION}.\n         Use '{new}' instead.\n"
        )
    sys.stderr.write(msg)
    sys.stderr.flush()


def _deprecated(old: str, new: str, target: str) -> Callable[[], Any]:
    module_name, func_name = target.split(":")

    def _entry() -> Any:
        _warn(old, new)
        return getattr(import_module(module_name), func_name)()

    _entry.__name__ = _entry.__qualname__ = old.replace("-", "_")
    _entry.__doc__ = f"Deprecated alias for '{new}'."
    return _entry


nema_quant = _deprecated("nema_quant", "chameleoniq_quant", "nema_quant.__main__:main")
nema_quant_iter = _deprecated(
    "nema_quant_iter", "chameleoniq_quant_iter", "nema_quant_iter.__main__:main"
)
nema_merge = _deprecated("nema_merge", "chameleoniq_merge", "nema_merge.__main__:main")
nema_coord = _deprecated("nema_coord", "chameleoniq_coord", "nema_quant.utils:_main")
