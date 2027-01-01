"""Run-time instrumentation of estimator methods.

How it works: ``enable()`` walks every class that inherits from
``sklearn.base.BaseEstimator`` or ``TransformerMixin`` (including classes from
third-party packages and user code, and the mixins in their MRO) and replaces
``fit``, ``fit_transform``, ``transform`` and ``fit_resample`` wherever a class
defines them in its own ``__dict__``. Plain functions get a thin wrapper;
descriptors such as sklearn's ``available_if`` get a wrapping descriptor so that
``hasattr`` keeps its meaning. A ``__init_subclass__`` hook on ``BaseEstimator``
instruments classes that are defined after ``enable()``. Every wrapper calls
:func:`dispatch`, which records what it needs and then calls the original.
"""

from __future__ import annotations

import functools
import inspect
import re
import sys
from collections import Counter

import numpy as np

from . import _fingerprint as fp
from ._callsite import user_call_site
from ._errors import internal_error
from ._state import LOCAL, SHAPE_ONLY_ATTRIBUTES, STORE, SYNTHETIC, FitRecord

METHODS = ("fit", "fit_transform", "transform", "fit_resample")
FIT_METHODS = ("fit", "fit_transform", "fit_resample")

_PATCHED: dict = {}  # (class, name) -> (original attribute, our replacement)
_SUBCLASS_HOOK: dict = {}


# --------------------------------------------------------------------------- dispatch


def _arg(args, kwargs, pos, name):
    if len(args) > pos:
        return args[pos]
    return kwargs.get(name)


def _call_nested(bound, args, kwargs):
    LOCAL.depth += 1
    try:
        return bound(*args, **kwargs)
    finally:
        LOCAL.depth -= 1


_FUNCTION_REPR = re.compile(r"<(?:function|built-in function) ([\w.<>]+) at 0x[0-9a-fA-F]+>")
_UFUNC_REPR = re.compile(r"<ufunc '(\w+)'>")


def readable_repr(est) -> str:
    """One-line repr with functions shown by name, for use in suggested code."""
    text = " ".join(repr(est).split())
    text = _FUNCTION_REPR.sub(r"\1", text)
    return _UFUNC_REPR.sub(r"np.\1", text)


def _is_estimator(obj) -> bool:
    return hasattr(obj, "get_params") and hasattr(obj, "fit") and not isinstance(obj, type)


def _estimators_in(value):
    if _is_estimator(value):
        return [value]
    found = []
    if isinstance(value, (list, tuple)):
        for item in value:
            if _is_estimator(item):
                found.append(item)
            elif isinstance(item, tuple):
                found.extend(part for part in item if _is_estimator(part))
    return found


def fitted_state(est, _depth: int = 0) -> dict:
    """What a fit learned: instance attributes that are not constructor parameters.

    Estimators held in parameters (the steps of a Pipeline, the parts of a
    FeatureUnion) are fitted in place, so their fitted state is included under
    the parameter's name. Shape bookkeeping (``n_features_in_``,
    ``feature_names_in_``, ``n_samples_seen_``) is left out.
    """
    state: dict = {}
    if _depth > 6:
        return state
    try:
        params = est.get_params(deep=False)
    except Exception:
        params = {}
    for key, value in getattr(est, "__dict__", {}).items():
        if key in SHAPE_ONLY_ATTRIBUTES:
            continue
        if key in params:
            for i, sub in enumerate(_estimators_in(value)):
                sub_state = fitted_state(sub, _depth + 1)
                if sub_state:
                    state[(key, i)] = sub_state
        else:
            state[key] = value
    return state


def is_stateless(est) -> bool:
    """True when the fit learned nothing: see :func:`fitted_state`."""
    return not fitted_state(est)


def dispatch(name, est, bound, args, kwargs):
    if not STORE.enabled or LOCAL.suspended:
        return bound(*args, **kwargs)
    if name == "fit":
        try:
            return _dispatch(name, est, bound, args, kwargs)
        finally:
            from ._hooks import unwrap_search_cv

            unwrap_search_cv(est)
    return _dispatch(name, est, bound, args, kwargs)


def _dispatch(name, est, bound, args, kwargs):
    if LOCAL.folds:
        if name in FIT_METHODS:
            out = _fit_in_fold(name, est, bound, args, kwargs)
        else:
            out = _call_nested(bound, args, kwargs)
        if name != "fit":
            try:
                _note_made_rows(LOCAL.folds[-1], name, _arg(args, kwargs, 0, "X"), out)
            except Exception as exc:
                internal_error("recording the rows made inside a fold", exc)
        return out
    if LOCAL.depth > 0:
        return _call_nested(bound, args, kwargs)
    try:
        if name == "transform":
            return _transform_top(est, bound, args, kwargs)
        return _fit_top(name, est, bound, args, kwargs)
    finally:
        fp.clear_cache()


def _transform_top(est, bound, args, kwargs):
    X = _arg(args, kwargs, 0, "X")
    in_fps = fp.fingerprints(X)
    out = _call_nested(bound, args, kwargs)
    if in_fps is not None:
        try:
            rec = STORE.record_for(est)
            add_edges(rec.id if rec is not None else None, in_fps, X, out)
        except Exception as exc:
            internal_error("recording the lineage of a transform", exc)
    return out


def add_edges(rec_id, in_fps, X, out) -> None:
    """Link each changed output row to its input row; remember unchanged rows by object.

    A row that a transformer passes through unchanged (an imputer on a row
    without missing values, a selector that keeps every column) has the same
    fingerprint before and after. Linking it to itself would make the raw
    data look as if it had passed through the transformer, so such rows are
    recorded only for the output object itself (see ``Store.passthrough``)
    and count only when that very object, or data derived from it by further
    instrumented steps, is evaluated.
    """
    out_fps = fp.fingerprints(out, use_cache=False)
    if out_fps is None or len(out_fps) != len(in_fps):
        return
    carried = STORE.passthrough_for(X)
    unchanged: dict = {}
    with STORE.lock:
        edges = STORE.edges
        for o, i in zip(out_fps.tolist(), in_fps.tolist()):
            via = carried.get(i, ())
            if o == i:
                recs = set(via)
                if rec_id is not None:
                    recs.add(rec_id)
                if recs:
                    unchanged[o] = unchanged.get(o, frozenset()) | frozenset(recs)
                continue
            if rec_id is not None or i in edges:
                # An object without a fit record (fitted before enable() or inside another
                # object's fit) only matters for continuing an existing lineage.
                edges.setdefault(o, set()).add((rec_id, i))
            for r in via:
                edges.setdefault(o, set()).add((r, i))
    if out is not X:
        STORE.set_passthrough(out, unchanged)


def _add_resample_edges(rec: FitRecord, X, y, out) -> None:
    X_res = out[0]
    out_fps = fp.fingerprints(X_res, use_cache=False)
    if out_fps is None:
        return
    in_counter = rec.counter
    out_counter = Counter(out_fps.tolist())
    created = 0
    for f, c in out_counter.items():
        created += c if f not in in_counter else max(0, c - in_counter[f])
    rec.n_created = created
    rec.sources = _oversampled_rows(rec.fps, y, out[1] if len(out) > 1 else None)
    carried = STORE.passthrough_for(X)
    with STORE.lock:
        for o in out_counter:
            STORE.edges.setdefault(o, set()).add((rec.id, o if o in in_counter else SYNTHETIC))
    STORE.set_passthrough(X_res, {o: carried[o] for o in out_counter if o in carried})


def _oversampled_rows(in_fps, y, y_res) -> Counter:
    """Input rows of the classes whose count grew: the only rows new rows can be made from."""
    if y is None or y_res is None:
        return Counter(in_fps.tolist())
    y_in = np.asarray(y)
    before = Counter(y_in.tolist())
    after = Counter(np.asarray(y_res).tolist())
    grown = {c for c, n in after.items() if n > before.get(c, 0)}
    if not grown:
        return Counter()
    mask = np.fromiter((v in grown for v in y_in.tolist()), dtype=bool, count=len(y_in))
    return Counter(in_fps[mask].tolist())


def _fit_top(name, est, bound, args, kwargs):
    X = _arg(args, kwargs, 0, "X")
    y = _arg(args, kwargs, 1, "y")
    site = user_call_site(sys._getframe(1))
    in_fps = fp.fingerprints(X)
    out = _call_nested(bound, args, kwargs)
    if in_fps is None:
        return out
    try:
        _record_fit(name, est, X, y, in_fps, out, site)
    except Exception as exc:
        internal_error(f"recording a {name} of {type(est).__name__}", exc)
    return out


def _record_fit(name, est, X, y, in_fps, out, site):
    is_sampler = name == "fit_resample"
    if not is_sampler and not hasattr(est, "transform") and name != "fit_transform":
        return  # only transformers and resamplers can change the data that is evaluated
    stateless = False if is_sampler else is_stateless(est)
    template = None
    if not stateless:
        try:
            from sklearn.base import clone

            template = clone(est)
        except Exception:
            template = None  # not clonable: reported without the re-fit check
    rec = FitRecord(
        id=STORE.next_id(),
        seq=STORE.next_id(),
        cls_name=type(est).__name__,
        est_repr=readable_repr(est),
        method=name,
        site=site,
        fps=in_fps,
        counter=Counter(in_fps.tolist()),
        y_passed=y is not None,
        stateless=stateless,
        is_sampler=is_sampler,
        template=template,
        X=None if stateless else X,
        y=None if stateless else y,
    )
    with STORE.lock:
        STORE.records[rec.id] = rec
        STORE.set_record_for(est, rec)
    if name == "fit_transform":
        add_edges(rec.id, in_fps, X, out)
    elif is_sampler and isinstance(out, tuple) and out:
        _add_resample_edges(rec, X, y, out)


_SAMPLE = 32


def _evaluated(ctx, fps) -> np.ndarray:
    """Which fingerprints are rows of the evaluated data (``ctx.uniq`` is sorted)."""
    where = np.minimum(np.searchsorted(ctx.uniq, fps), len(ctx.uniq) - 1)
    return ctx.uniq[where] == fps


def _needs_full_check(ctx, X) -> bool:
    """Cheap screening by a sample of rows before hashing every row of a fit inside a fold.

    No full check is needed when the fit got exactly the split's training rows
    (same length and the sampled rows equal the training rows at the same
    positions), or when none of the sampled rows is a row of the evaluated data
    (for example the input of a later pipeline step). The sample is dense
    enough to hit the evaluated data if they are only a part of the fit input.
    """
    ncols = fp.n_columns(X)
    if ctx.n_features is not None and ncols is not None and ncols != ctx.n_features:
        return False
    n = fp.n_rows(X)
    if not n:
        return False
    size = max(_SAMPLE, 2 * n // len(ctx.ev.fps) + 1)
    pos = np.unique(np.linspace(0, n - 1, min(size, n)).astype(np.intp))
    sample = fp.fingerprints(fp.take_rows(X, pos), use_cache=False)
    if sample is None:
        return True
    if n == len(ctx.train_fps) and np.array_equal(sample, ctx.train_fps[pos]):
        return False
    return bool(np.any(_evaluated(ctx, sample)))


def _fit_in_fold(name, est, bound, args, kwargs):
    ctx = LOCAL.folds[-1]
    X = _arg(args, kwargs, 0, "X")
    in_fps = None
    try:
        if _needs_full_check(ctx, X):
            in_fps = fp.fingerprints(X)
    except Exception as exc:
        internal_error("screening a fit inside a fold", exc)
    frame = sys._getframe(1)
    site = user_call_site(frame) if in_fps is not None else None
    y = _arg(args, kwargs, 1, "y")
    out = _call_nested(bound, args, kwargs)
    if in_fps is not None:
        from ._analysis import check_fit_in_fold
        from ._findings import LeakageError

        try:
            check_fit_in_fold(ctx, name, est, X, in_fps, y is not None, site, frame)
        except LeakageError:
            raise
        except Exception as exc:
            internal_error("checking a fit inside a fold", exc)
    return out


_MADE_SAMPLE = 256


def _note_made_rows(ctx, name, X, out) -> None:
    """Remember rows a step made inside a fold: an imputed row or an extra copy of a row.

    Such a row can equal a test row by coincidence, so a later fit on it is no
    evidence that the fit saw the test row. Every row is hashed only when some
    of a sample of the output rows are rows of the evaluated data.
    """
    if name == "fit_resample":
        out = out[0]
    ncols = fp.n_columns(out)
    if out is X or (ctx.n_features is not None and ncols is not None and ncols != ctx.n_features):
        return
    n = fp.n_rows(out)
    if not n:
        return
    pos = np.unique(np.linspace(0, n - 1, min(_MADE_SAMPLE, n)).astype(np.intp))
    sample = fp.fingerprints(fp.take_rows(out, pos), use_cache=False)
    if sample is None or not _evaluated(ctx, sample).any():
        ctx.made_unknown = True
        return
    in_fps = fp.fingerprints(X)
    out_fps = fp.fingerprints(out, use_cache=False)
    if in_fps is None or out_fps is None:
        return
    if name == "fit_resample":
        values, counts = np.unique(out_fps, return_counts=True)
        before = Counter(in_fps.tolist())
        grown = [before.get(v, 0) < c for v, c in zip(values.tolist(), counts.tolist())]
        made = values[np.array(grown, dtype=bool)]
    elif len(out_fps) == len(in_fps):
        made = np.unique(out_fps[out_fps != in_fps])
    else:
        return
    if len(made):
        ctx.made.append(made)


# --------------------------------------------------------------------------- patching


def _is_ours(attr) -> bool:
    for _ in range(8):
        if attr is None:
            return False
        if getattr(attr, "__foldleak_original__", None) is not None:
            return True
        attr = getattr(attr, "__wrapped__", None)
    return False


def _wrap_function(orig, name):
    @functools.wraps(orig)
    def wrapper(self, *args, **kwargs):
        return dispatch(name, self, functools.partial(orig, self), args, kwargs)

    wrapper.__foldleak_original__ = orig
    return wrapper


class _WrappedDescriptor:
    """Wraps a method descriptor (such as sklearn's ``available_if``) without changing hasattr."""

    def __init__(self, desc, name):
        self.desc = desc
        self.name = name
        self.__foldleak_original__ = desc
        self.__doc__ = getattr(desc, "__doc__", None)

    def __get__(self, obj, owner=None):
        bound = self.desc.__get__(obj, owner)
        if obj is None:
            return bound
        name = self.name

        @functools.wraps(bound)
        def call(*args, **kwargs):
            return dispatch(name, obj, bound, args, kwargs)

        return call


def _is_method_descriptor(attr) -> bool:
    if isinstance(attr, (staticmethod, classmethod, property)):
        return False
    return hasattr(type(attr), "__get__") and not inspect.isclass(attr)


def instrument_class(cls) -> None:
    for klass in getattr(cls, "__mro__", ()):
        if klass is object:
            continue
        for name in METHODS:
            attr = klass.__dict__.get(name)
            if attr is None or (klass, name) in _PATCHED or _is_ours(attr):
                continue
            if inspect.isfunction(attr):
                new = _wrap_function(attr, name)
            elif _is_method_descriptor(attr):
                new = _WrappedDescriptor(attr, name)
            else:
                continue
            try:
                setattr(klass, name, new)
            except (TypeError, AttributeError):
                continue
            _PATCHED[(klass, name)] = (attr, new)


def _all_subclasses(root):
    seen = set()
    stack = [root]
    while stack:
        cls = stack.pop()
        try:
            subs = cls.__subclasses__()
        except TypeError:
            subs = type.__subclasses__(cls)
        for sub in subs:
            if sub not in seen:
                seen.add(sub)
                stack.append(sub)
    return seen


def _roots():
    from sklearn.base import BaseEstimator, TransformerMixin

    roots = [BaseEstimator, TransformerMixin]
    imblearn_base = sys.modules.get("imblearn.base")
    if imblearn_base is not None and hasattr(imblearn_base, "SamplerMixin"):
        roots.append(imblearn_base.SamplerMixin)
    return roots


def instrument_all() -> None:
    for root in _roots():
        instrument_class(root)
        for cls in _all_subclasses(root):
            instrument_class(cls)
    _install_subclass_hook()


def _install_subclass_hook() -> None:
    from sklearn.base import BaseEstimator

    if _SUBCLASS_HOOK:
        return
    original = BaseEstimator.__dict__.get("__init_subclass__")

    def __init_subclass__(cls, **kwargs):
        if original is not None:
            original.__get__(None, cls)(**kwargs)
        else:
            super(BaseEstimator, cls).__init_subclass__(**kwargs)
        if STORE.enabled:
            instrument_class(cls)

    hook = classmethod(__init_subclass__)
    BaseEstimator.__init_subclass__ = hook
    _SUBCLASS_HOOK["original"] = original
    _SUBCLASS_HOOK["hook"] = hook


def restore_all() -> None:
    """Put back every original that is still directly replaced by our wrapper."""
    for (klass, name), (orig, new) in list(_PATCHED.items()):
        if klass.__dict__.get(name) is new:
            try:
                setattr(klass, name, orig)
            except (TypeError, AttributeError):
                continue
        # If another layer (e.g. sklearn's set_output) wrapped ours afterwards, our wrapper
        # stays inside it and passes every call straight through while disabled.
        del _PATCHED[(klass, name)]
    if _SUBCLASS_HOOK:
        from sklearn.base import BaseEstimator

        if BaseEstimator.__dict__.get("__init_subclass__") is _SUBCLASS_HOOK["hook"]:
            if _SUBCLASS_HOOK["original"] is None:
                del BaseEstimator.__init_subclass__
            else:
                BaseEstimator.__init_subclass__ = _SUBCLASS_HOOK["original"]
        _SUBCLASS_HOOK.clear()


def patched_count() -> int:
    return len(_PATCHED)
