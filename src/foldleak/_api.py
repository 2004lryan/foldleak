"""enable / disable / report / clear."""

from __future__ import annotations

from ._findings import Finding
from ._state import STORE

_ACTIONS = ("warn", "raise", "record")


class _Session:
    """Returned by :func:`enable`; use it as a context manager to disable on exit."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        disable()
        return False


def enable(action: str = "warn", verify: bool = True) -> _Session:
    """Start recording fits and checking cross-validation splits.

    Only fits made after this call are recorded, so call it before any
    preprocessing is fitted (at the top of the script).

    Args:
        action: ``"warn"`` emits a :class:`LeakageWarning` per finding,
            ``"raise"`` raises :class:`LeakageError` from the evaluation call,
            ``"record"`` only collects findings for :func:`report`.
        verify: before reporting a fitted transformer, re-fit copies of it on
            the training rows only (and with a shuffled ``y``) to confirm that
            its output depends on the rows it saw (and on ``y``). Turn off to
            report every stateful fit that saw test rows.

    Returns an object that can be used as ``with foldleak.enable(): ...``.
    """
    if action not in _ACTIONS:
        raise ValueError(f"action must be one of {_ACTIONS}, got {action!r}")
    from . import _hooks, _instrument

    with STORE.lock:
        STORE.action = action
        STORE.verify = bool(verify)
        if not STORE.enabled:
            STORE.enabled = True
            _instrument.instrument_all()
            _hooks.install()
    return _Session()


def disable() -> None:
    """Stop recording and put back the original scikit-learn methods. Findings are kept."""
    from . import _fingerprint, _hooks, _instrument

    with STORE.lock:
        STORE.enabled = False
        _hooks.uninstall()
        _instrument.restore_all()
        _fingerprint.clear_cache()


def is_enabled() -> bool:
    return STORE.enabled


def report() -> list[Finding]:
    """All findings so far, oldest first."""
    with STORE.lock:
        return list(STORE.findings)


def clear() -> None:
    """Forget all recorded fits, lineage and findings (frees the data references they hold)."""
    STORE.clear()
