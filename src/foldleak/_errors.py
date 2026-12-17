"""Internal failures must never break the user's code, but must not pass silently either."""

from __future__ import annotations

import warnings

_REPORTED: set = set()


def internal_error(where: str, exc: BaseException) -> None:
    """Emit one RuntimeWarning per kind of failure; foldleak then skips that step."""
    key = (where, type(exc).__name__)
    if key in _REPORTED:
        return
    _REPORTED.add(key)
    warnings.warn(
        f"foldleak: {where} failed ({type(exc).__name__}: {exc}); this step is not checked. "
        "Please report it at https://github.com/2004lryan/foldleak/issues",
        RuntimeWarning,
        stacklevel=2,
    )
