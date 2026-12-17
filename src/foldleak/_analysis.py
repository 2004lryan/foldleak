"""Lineage tracing, the per-split leak check, verification and suggested fixes."""

from __future__ import annotations

import pickle
import sys
import warnings
from collections import Counter

import numpy as np

from . import _fingerprint as fp
from ._callsite import UNKNOWN, CallSite, user_call_site
from ._findings import Finding, FoldOverlap, LeakageError, LeakageWarning
from ._instrument import fitted_state, is_stateless, readable_repr
from ._state import LOCAL, STORE, SYNTHETIC, EvalContext, FoldContext

_ENTRY_FUNCTIONS = frozenset(
    {
        "cross_val_score",
        "cross_validate",
        "cross_val_predict",
        "learning_curve",
        "validation_curve",
        "permutation_test_score",
    }
)


# --------------------------------------------------------------------------- entry point


class _Entry:
    def __init__(self, name, estimator, search, site):
        self.name = name
        self.estimator = estimator
        self.search = search
        self.site = site


def _find_entry() -> _Entry:
    from sklearn.model_selection._search import BaseSearchCV

    frame = sys._getframe(2)
    found = None
    f = frame
    while f is not None:
        module = f.f_globals.get("__name__", "") or ""
        if module.startswith("sklearn.model_selection"):
            code = f.f_code.co_name
            if code in _ENTRY_FUNCTIONS:
                found = (code, f.f_locals.get("estimator"), None, f)
            elif code == "fit":
                obj = f.f_locals.get("self")
                if isinstance(obj, BaseSearchCV):
                    found = (f"{type(obj).__name__}.fit", getattr(obj, "estimator", None), obj, f)
        f = f.f_back
    if found is None:
        return _Entry("cross-validation", None, None, user_call_site(frame))
    name, estimator, search, f = found
    return _Entry(name, estimator, search, user_call_site(f))


# --------------------------------------------------------------------------- lineage


def _ancestors(fp_value, edges, memo, visiting):
    """Map record id -> set of input fingerprints this row derives from, over all steps."""
    hit = memo.get(fp_value)
    if hit is not None:
        return hit
    if fp_value in visiting:
        return {}
    visiting.add(fp_value)
    result: dict = {}
    for rec_id, parent in edges.get(fp_value, ()):
        if rec_id is not None:
            result.setdefault(rec_id, set()).add(parent)
        if parent is not SYNTHETIC and parent != fp_value:
            for r, s in _ancestors(parent, edges, memo, visiting).items():
                result.setdefault(r, set()).update(s)
    visiting.discard(fp_value)
    memo[fp_value] = result
    return result


def _per_fold_counts(row_anc, idx, rec_ids):
    counts = {r: Counter() for r in rec_ids}
    for i in idx:
        for r, parents in row_anc[i].items():
            c = counts.get(r)
            if c is not None:
                for p in parents:
                    c[p] += 1
    return counts


def _leaked(F: Counter, a_test: Counter, a_train: Counter) -> int:
    """Test rows the fit saw, counting multiplicity.

    A value that occurs in the fit k times can only be credited to test rows
    once the training rows' copies of the same value are used up; so identical
    rows that sit legitimately in both training and test do not count.
    """
    total = 0
    for f, n_test in a_test.items():
        if f is SYNTHETIC:
            continue
        extra = F.get(f, 0) - a_train.get(f, 0)
        if extra > 0:
            total += min(n_test, extra)
    return total


def _resample_overlap(F: Counter, a_test: Counter, a_train: Counter) -> int:
    """Test rows whose values were used to make training rows of this split."""
    if a_train.get(SYNTHETIC, 0) > 0:
        return sum(min(n, F.get(f, 0)) for f, n in a_test.items() if f is not SYNTHETIC)
    total = 0
    for f, n_test in a_test.items():
        if f is SYNTHETIC:
            continue
        n_train = a_train.get(f, 0)
        excess = n_train + n_test - F.get(f, 0)
        if n_train > 0 and excess > 0:
            total += min(n_test, excess)
    return total


# --------------------------------------------------------------------------- verification


def _take(data, idx):
    if data is None:
        return None
    if hasattr(data, "iloc"):
        return data.iloc[idx]
    if isinstance(data, (list, tuple)):
        return [data[i] for i in idx]
    return data[idx]


def _values_equal(a, b, depth: int = 0) -> bool:
    """Compare two learned values: arrays, numbers, containers and fitted estimators."""
    if depth > 8:
        return True
    if a is b:
        return True
    if fitted_estimator(a) or fitted_estimator(b):
        if type(a) is not type(b):
            return False
        return _values_equal(fitted_state(a), fitted_state(b), depth + 1)
    if hasattr(a, "toarray") and hasattr(b, "toarray"):
        if a.shape != b.shape:
            return False
        a, b = a.toarray(), b.toarray()
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False
        if a.dtype.kind in "fc" and b.dtype.kind in "fc":
            return bool(np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True))
        if a.dtype.kind == "O" or b.dtype.kind == "O":
            return all(_values_equal(x, z, depth + 1) for x, z in zip(a.ravel(), b.ravel()))
        return bool(np.array_equal(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_values_equal(a[k], b[k], depth + 1) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_values_equal(x, z, depth + 1) for x, z in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return bool(np.isclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True))
    try:
        result = a == b
        if isinstance(result, bool):
            return result
        return bool(np.all(result))
    except Exception:
        pass
    try:
        return pickle.dumps(a) == pickle.dumps(b)
    except Exception:
        return False


def fitted_estimator(obj) -> bool:
    return hasattr(obj, "get_params") and hasattr(obj, "fit") and not isinstance(obj, type)


def _fit_state(template, X, y):
    from sklearn.base import clone

    est = clone(template)
    if y is None:
        est.fit(X)
    else:
        est.fit(X, y)
    return fitted_state(est)


def _verify(rec, remove: Counter):
    """Re-fit copies of the transformer to see whether what it learns depends on the rows (and y).

    One copy is fitted on all rows the original saw, one on the training rows
    of the most affected split. If their learned attributes are equal, the fit
    learned nothing from the rows (for example PolynomialFeatures, which only
    records the number of columns) and nothing is reported. If ``y`` was
    passed, a third copy is fitted with ``y`` shuffled to tell supervised from
    unsupervised fits. Returns (data_dependent, y_dependent); when a copy
    cannot be fitted the answer is the conservative (True, y was passed).
    """
    if rec.verified is not None:
        return rec.verified
    conservative = (True, rec.y_passed)
    if not STORE.verify or rec.template is None or rec.X is None:
        return conservative
    left = Counter(remove)
    keep = []
    for j, f in enumerate(rec.fps.tolist()):
        if left.get(f, 0) > 0:
            left[f] -= 1
        else:
            keep.append(j)
    if not keep:
        return conservative
    keep_arr = np.asarray(keep)
    saved = LOCAL.suspended
    LOCAL.suspended = True
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = _fit_state(rec.template, rec.X, rec.y)
            part = _fit_state(rec.template, _take(rec.X, keep_arr), _take(rec.y, keep_arr))
            if _values_equal(full, part):
                result = (False, False)
            elif not rec.y_passed:
                result = (True, False)
            else:
                again = _fit_state(rec.template, rec.X, rec.y)
                if not _values_equal(full, again):
                    result = (True, True)  # not deterministic: cannot tell, assume y matters
                else:
                    perm = np.random.default_rng(0).permutation(len(rec.fps))
                    shuffled = _take(rec.y, perm)
                    if hasattr(shuffled, "set_axis") and hasattr(rec.y, "index"):
                        shuffled = shuffled.set_axis(rec.y.index)
                    other = _fit_state(rec.template, rec.X, shuffled)
                    result = (True, not _values_equal(full, other))
    except Exception:
        result = conservative
    finally:
        LOCAL.suspended = saved
    rec.verified = result
    return result


# --------------------------------------------------------------------------- fixes


def _compact(obj) -> str:
    return readable_repr(obj)


def _step_name(est) -> str:
    return type(est).__name__.lower()


def _prefixed_grid(grid, prefix):
    if isinstance(grid, dict):
        return {f"{prefix}__{k}": v for k, v in grid.items()}
    if isinstance(grid, (list, tuple)) and all(isinstance(g, dict) for g in grid):
        return [_prefixed_grid(g, prefix) for g in grid]
    return None


def _suggest_fix(chain, entry: _Entry, sampler: bool) -> str:
    steps = [r.est_repr for r in chain]
    model = _compact(entry.estimator) if entry.estimator is not None else "model"
    pipeline = f"make_pipeline({', '.join(steps + [model])})"
    module = "imblearn.pipeline" if sampler else "sklearn.pipeline"
    lines = [f"from {module} import make_pipeline"]
    names = ", ".join(dict.fromkeys(r.cls_name for r in chain))
    if entry.search is not None:
        search = entry.search
        grid_attr = "param_grid" if hasattr(search, "param_grid") else "param_distributions"
        grid = getattr(search, grid_attr, None)
        prefix = _step_name(entry.estimator) if entry.estimator is not None else "model"
        new_grid = _prefixed_grid(grid, prefix)
        grid_text = repr(new_grid) if new_grid is not None else grid_attr
        if len(grid_text) > 100:
            grid_text = f"{grid_attr}  # every key prefixed with '{prefix}__'"
        lines.append(f"{type(search).__name__}({pipeline}, {grid_text}, ...).fit(X, y)")
    else:
        lines.append(f"{entry.name}({pipeline}, X, y, ...)")
    lines.append(
        f"# X, y: the data before {chain[0].cls_name}, so that each split fits {names} "
        "on its training rows only"
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- findings


def _emit(new_findings) -> None:
    if not new_findings:
        return
    if STORE.action == "raise":
        raise LeakageError(new_findings)
    if STORE.action == "warn":
        for f in new_findings:
            warnings.warn_explicit(
                str(f),
                LeakageWarning,
                filename=f.evaluated_at_path or "<unknown>",
                lineno=int(f.evaluated_at.rsplit(":", 1)[-1] or 0)
                if ":" in f.evaluated_at
                else 0,
            )


def _add_finding(key, finding) -> bool:
    with STORE.lock:
        if key in STORE.finding_index:
            return False
        STORE.finding_index[key] = finding
        STORE.findings.append(finding)
        return True


def _severity(supervised: bool) -> str:
    return "high" if supervised else "medium"


def analyze_evaluation(X, splits) -> None:
    """Check every split of one evaluation against the fits in the lineage of X."""
    entry = _find_entry()
    fps = fp.fingerprints(X, use_cache=False)
    if fps is None:
        return
    STORE.remember_evaluation(EvalContext(X, fps, splits, entry.name, entry.site))
    with STORE.lock:
        edges = dict(STORE.edges)
        records = dict(STORE.records)
    if not edges:
        return
    memo: dict = {}
    by_fp = {}
    for f in set(fps.tolist()):
        by_fp[f] = _ancestors(f, edges, memo, set())
    row_anc = [by_fp[f] for f in fps.tolist()]
    involved = set()
    for anc in by_fp.values():
        involved.update(anc)
    recs = [records[r] for r in involved if r in records]
    if not recs:
        return
    chain = sorted(recs, key=lambda r: r.seq)
    candidates = [r for r in recs if not r.stateless]
    if not candidates:
        return
    cand_ids = [r.id for r in candidates]

    per_rec: dict = {r.id: [] for r in candidates}
    removal: dict = {}
    for k, (train, test) in enumerate(splits, start=1):
        a_test = _per_fold_counts(row_anc, test, cand_ids)
        a_train = _per_fold_counts(row_anc, train, cand_ids)
        for rec in candidates:
            if rec.is_sampler:
                if rec.n_created == 0:
                    continue
                seen = _resample_overlap(rec.counter, a_test[rec.id], a_train[rec.id])
            else:
                seen = _leaked(rec.counter, a_test[rec.id], a_train[rec.id])
            seen = min(seen, len(test))
            if seen > 0:
                per_rec[rec.id].append(FoldOverlap(k, seen, len(test)))
                if rec.id not in removal or seen > removal[rec.id][0]:
                    removal[rec.id] = (seen, _removal(rec, a_test[rec.id], a_train[rec.id]))

    sampler_in_chain = any(r.is_sampler for r in chain)
    new = []
    for rec in sorted(candidates, key=lambda r: r.seq):
        folds = per_rec[rec.id]
        if not folds:
            continue
        if rec.is_sampler:
            supervised = True
        else:
            dependent, y_dependent = _verify(rec, removal[rec.id][1])
            if not dependent:
                continue
            supervised = y_dependent if STORE.verify else rec.y_passed
        first = folds[0]
        if rec.is_sampler:
            what = (
                f"{rec.cls_name} resampled at {rec.site.short} created {rec.n_created} rows "
                f"from all {len(rec.fps)} rows it saw; {first.rows_seen} of the "
                f"{first.test_rows} rows in test fold {first.fold} were used to create "
                "training rows of that split (supervised: resampling uses y)"
            )
            kind = "resampled-before-evaluation"
        else:
            tag = "supervised: the fit used y" if supervised else "unsupervised"
            what = (
                f"{rec.cls_name} fitted at {rec.site.short} saw {first.rows_seen} of the "
                f"{first.test_rows} rows in test fold {first.fold} ({tag})"
            )
            kind = "fitted-before-evaluation"
        message = (
            f"{what}; {len(folds)} of {len(splits)} folds affected. "
            f"Evaluated by {entry.name} at {entry.site.short}."
        )
        finding = Finding(
            estimator=rec.cls_name,
            fitted_at=rec.site.short,
            fit_method=rec.method,
            kind=kind,
            evaluation=entry.name,
            evaluated_at=entry.site.short,
            supervised=supervised,
            severity=_severity(supervised),
            folds=folds,
            n_folds=len(splits),
            message=message,
            fix=_suggest_fix(chain, entry, sampler_in_chain),
            fitted_at_path=rec.site.filename,
            evaluated_at_path=entry.site.filename,
        )
        key = ("before", rec.id, entry.name, entry.site)
        if _add_finding(key, finding):
            new.append(finding)
    _emit(new)


def _removal(rec, a_test: Counter, a_train: Counter) -> Counter:
    """How many copies of each value to drop from the fit to leave only training rows."""
    out = Counter()
    for f, n_test in a_test.items():
        if f is SYNTHETIC:
            continue
        extra = rec.counter.get(f, 0) - a_train.get(f, 0)
        if extra > 0:
            out[f] = min(n_test, extra)
    return out


# --------------------------------------------------------------------------- during folds


def fold_context(X, train, test) -> FoldContext | None:
    if X is None or train is None or test is None:
        return None
    ev = STORE.evaluation_for(X)
    if ev is None:
        fps = fp.fingerprints(X, use_cache=False)
        if fps is None:
            return None
        ev = EvalContext(X, fps, [], "cross-validation", UNKNOWN)
        STORE.remember_evaluation(ev)
    train = np.asarray(train)
    test = np.asarray(test)
    key = (len(train), test.tobytes())
    ctx = ev.folds.get(key)
    if ctx is not None:
        return ctx
    if ev.uniq is None:
        ev.uniq, ev.inverse = np.unique(ev.fps, return_inverse=True)
    fold = None
    for k, (_, te) in enumerate(ev.splits, start=1):
        if len(te) == len(test) and np.array_equal(te, test):
            fold = k
            break
    m = len(ev.uniq)
    ctx = FoldContext(
        X=X,
        uniq=ev.uniq,
        train_counts=np.bincount(ev.inverse[train], minlength=m),
        test_counts=np.bincount(ev.inverse[test], minlength=m),
        train_fps=ev.fps[train],
        n_features=fp.n_columns(X),
        fold=fold,
        n_folds=len(ev.splits),
        evaluation=ev.evaluation,
        evaluated_at=ev.evaluated_at,
    )
    if len(ev.folds) < 64:
        ev.folds[key] = ctx
    return ctx


def check_fit_in_fold(ctx: FoldContext, name, est, in_fps, y_passed, site: CallSite) -> None:
    if len(in_fps) == 0:
        return
    values, counts = np.unique(in_fps, return_counts=True)
    pos = np.searchsorted(ctx.uniq, values)
    if np.any(pos >= len(ctx.uniq)) or np.any(ctx.uniq[np.minimum(pos, len(ctx.uniq) - 1)] != values):
        return  # not rows of the evaluated data (e.g. the input of a later pipeline step)
    extra = counts - ctx.train_counts[pos]
    seen = int(np.minimum(ctx.test_counts[pos], np.maximum(extra, 0)).sum())
    if seen <= 0:
        return
    if name != "fit_resample" and is_stateless(est):
        return
    n_test = int(ctx.test_counts.sum())
    seen = min(seen, n_test)
    supervised = y_passed or name == "fit_resample"
    tag = "supervised: the fit used y" if supervised else "unsupervised"
    fold_text = f"fold {ctx.fold}" if ctx.fold is not None else "a fold"
    message = (
        f"{type(est).__name__} fitted at {site.short} during {fold_text} of {ctx.evaluation} "
        f"saw {seen} of the {n_test} rows in that test fold ({tag}). "
        f"Evaluated by {ctx.evaluation} at {ctx.evaluated_at.short}."
    )
    fix = (
        f"# Inside fit(), {type(est).__name__} must be fitted only on the X passed to fit();\n"
        "# do not fit it on data captured from outside, such as a global array."
    )
    key = ("during", type(est).__name__, site, ctx.evaluation, ctx.evaluated_at)
    overlap = FoldOverlap(ctx.fold or 0, seen, n_test)
    with STORE.lock:
        existing = STORE.finding_index.get(key)
        if existing is not None:
            if all(o.fold != overlap.fold for o in existing.folds):
                existing.folds.append(overlap)
            return
    finding = Finding(
        estimator=type(est).__name__,
        fitted_at=site.short,
        fit_method=name,
        kind="fitted-during-evaluation",
        evaluation=ctx.evaluation,
        evaluated_at=ctx.evaluated_at.short,
        supervised=supervised,
        severity=_severity(supervised),
        folds=[overlap],
        n_folds=ctx.n_folds,
        message=message,
        fix=fix,
        fitted_at_path=site.filename,
        evaluated_at_path=ctx.evaluated_at.filename,
    )
    if _add_finding(key, finding):
        _emit([finding])
