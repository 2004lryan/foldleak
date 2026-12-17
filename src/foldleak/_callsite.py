"""Find the line of user code that triggered a call."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

# Frames from these top-level packages are library code, not the user's.
_LIBRARY_PACKAGES = frozenset(
    {
        "foldleak",
        "sklearn",
        "numpy",
        "pandas",
        "scipy",
        "joblib",
        "imblearn",
        "threadpoolctl",
        "functools",
        "contextlib",
    }
)


@dataclass(frozen=True)
class CallSite:
    filename: str
    lineno: int
    function: str

    @property
    def short(self) -> str:
        return f"{os.path.basename(self.filename)}:{self.lineno}"

    def __str__(self) -> str:
        return self.short


UNKNOWN = CallSite("<unknown>", 0, "<unknown>")


def _is_library(frame) -> bool:
    module = frame.f_globals.get("__name__", "") or ""
    if module.split(".")[0] in _LIBRARY_PACKAGES:
        return True
    filename = frame.f_code.co_filename
    return "site-packages" in filename or "dist-packages" in filename


def user_call_site(frame=None) -> CallSite:
    """The innermost frame, starting at ``frame`` and moving outwards, that is user code."""
    f = frame if frame is not None else sys._getframe(1)
    while f is not None:
        if not _is_library(f):
            return CallSite(f.f_code.co_filename, f.f_lineno, f.f_code.co_name)
        f = f.f_back
    return UNKNOWN
