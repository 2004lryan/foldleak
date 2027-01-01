"""Hooks into scikit-learn's model-selection internals.

``check_cv`` is replaced in ``sklearn.model_selection._validation`` and
``_search``. Every evaluation entry point (``cross_val_score``,
``cross_validate``, ``cross_val_predict``, ``learning_curve``,
``validation_curve``, ``permutation_test_score`` and the ``fit`` of
``GridSearchCV``/``RandomizedSearchCV`` and the halving searches) looks the
name up there at call time, so the hook works no matter how the user imported
the entry point. The splitter it returns records the actual splits in the
parent process and runs the leak analysis before any model is fitted.

``_fit_and_score`` and ``_fit_and_predict`` are replaced so that fits made
while one split is being trained (in this process) can be checked against that
split's test rows. The hooks are plain module-level functions: when joblib
sends them to worker processes they arrive as references to this module,
where they simply call scikit-learn's original.
"""

from __future__ import annotations

import inspect
from dataclasses import replace

import numpy as np

from . import _fingerprint as fp
from ._state import LOCAL, STORE

_ORIGINALS: dict = {}
_SIGNATURES: dict = {}


def _validation():
    from sklearn.model_selection import _validation

    return _validation


def _search():
    from sklearn.model_selection import _search

    return _search


def _original(name):
    orig = _ORIGINALS.get(name)
    if orig is not None:
        return orig
    return getattr(_validation(), name)


class _RecordingSplitter:
    """Delegates to the real splitter; ``split`` also runs the leak analysis."""

    def __init__(self, cv):
        self._foldleak_cv = cv

    def __getattr__(self, name):
        if name == "_foldleak_cv":
            raise AttributeError(name)
        return getattr(self._foldleak_cv, name)

    def __repr__(self):
        return repr(self._foldleak_cv)

    def split(self, *args, **kwargs):
        cv = self._foldleak_cv
        splits = [(np.asarray(tr), np.asarray(te)) for tr, te in cv.split(*args, **kwargs)]
        X = args[0] if args else kwargs.get("X")
        if STORE.enabled and not LOCAL.suspended and not LOCAL.folds and X is not None:
            from ._analysis import analyze_evaluation
            from ._findings import LeakageError

            try:
                analyze_evaluation(X, splits)
            except LeakageError:
                raise
            except Exception as exc:
                from ._errors import internal_error

                internal_error("the leak check of a cross-validation call", exc)
        return iter(splits)


def unwrap_search_cv(est) -> None:
    """Search estimators keep the splitter as ``_checked_cv_orig``; give them back the real one."""
    state = getattr(est, "__dict__", None)
    if state and isinstance(state.get("_checked_cv_orig"), _RecordingSplitter):
        state["_checked_cv_orig"] = state["_checked_cv_orig"]._foldleak_cv


def check_cv(cv=5, y=None, *, classifier=False):
    real = _original("check_cv")(cv, y, classifier=classifier)
    if not STORE.enabled or LOCAL.suspended:
        return real
    return _RecordingSplitter(real)


def _bind(name, args, kwargs):
    orig = _original(name)
    sig = _SIGNATURES.get(name)
    if sig is None:
        sig = inspect.signature(orig)
        _SIGNATURES[name] = sig
    bound = sig.bind_partial(*args, **kwargs)
    return bound.arguments


def _run_in_fold(name, args, kwargs):
    orig = _original(name)
    if not STORE.enabled or LOCAL.suspended:
        return orig(*args, **kwargs)
    ctx = None
    try:
        a = _bind(name, args, kwargs)
        from ._analysis import fold_context

        ctx = fold_context(a.get("X"), a.get("y"), a.get("train"), a.get("test"))
    except Exception as exc:
        from ._errors import internal_error

        internal_error("preparing the check of a fold", exc)
        ctx = None
    if ctx is None:
        return orig(*args, **kwargs)
    # ctx is shared by every candidate of a search
    LOCAL.folds.append(replace(ctx, made=[], arrays={}, taken=[]))
    try:
        out = orig(*args, **kwargs)
    finally:
        LOCAL.folds.pop()
        fp.clear_cache()
        pending = []
        if not LOCAL.folds:
            pending, LOCAL.pending = LOCAL.pending, []
    if pending:
        from ._findings import LeakageError

        raise LeakageError(pending)
    return out


def _fit_and_score(*args, **kwargs):
    return _run_in_fold("_fit_and_score", args, kwargs)


def _fit_and_predict(*args, **kwargs):
    return _run_in_fold("_fit_and_predict", args, kwargs)


def _safe_indexing(X, indices, *, axis=0):
    """Note which rows train_test_split, shuffle and resample take."""
    from sklearn.utils import _safe_indexing as original

    out = original(X, indices, axis=axis)
    if STORE.enabled and not LOCAL.suspended and axis == 0 and _holds_rows(out):
        rows = np.asarray(indices)
        if rows.dtype.kind in "iu":
            STORE.set_taken(out, X, rows)
            if LOCAL.folds:
                taken = LOCAL.folds[-1].taken
                taken.append((X, rows))  # also keeps a temporary X until the fold ends
                del taken[:-4]
    return out


def _holds_rows(X) -> bool:
    """Rows of features or texts, not a list or array of target values."""
    shape = getattr(X, "shape", None)
    if shape is None:
        return isinstance(X, list) and len(X) > 0 and isinstance(X[0], (list, tuple, str))
    return len(shape) == 2 or len(shape) == 1 and getattr(X.dtype, "kind", "O") in "OUS"


# (module, attribute, hook, required). Older scikit-learn versions call check_cv from the
# halving-search module as well; newer ones do not have it there.
_TARGETS = (
    ("model_selection._validation", "check_cv", check_cv, True),
    ("model_selection._search", "check_cv", check_cv, True),
    ("model_selection._search_successive_halving", "check_cv", check_cv, False),
    ("model_selection._validation", "_fit_and_score", _fit_and_score, True),
    ("model_selection._search", "_fit_and_score", _fit_and_score, True),
    ("model_selection._validation", "_fit_and_predict", _fit_and_predict, True),
    ("model_selection._split", "_safe_indexing", _safe_indexing, False),
    ("utils._indexing", "_safe_indexing", _safe_indexing, False),
)
_INSTALLED: list = []


def install() -> None:
    if _INSTALLED:
        return
    import importlib

    missing = []
    for mod_name, attr, hook, required in _TARGETS:
        try:
            module = importlib.import_module(f"sklearn.{mod_name}")
        except ImportError:
            module = None
        current = getattr(module, attr, None)
        if current is hook:
            continue
        if current is None:
            if required:
                missing.append(f"sklearn.{mod_name}.{attr}")
            continue
        _ORIGINALS.setdefault(attr, current)
        setattr(module, attr, hook)
        _INSTALLED.append((module, attr, current, hook))
    if missing:
        import warnings

        warnings.warn(
            "foldleak could not hook " + ", ".join(missing) + "; this scikit-learn version "
            "is not supported and some checks will not run.",
            RuntimeWarning,
            stacklevel=3,
        )


def uninstall() -> None:
    while _INSTALLED:
        module, attr, original, hook = _INSTALLED.pop()
        if getattr(module, attr, None) is hook:
            setattr(module, attr, original)
    _ORIGINALS.clear()
