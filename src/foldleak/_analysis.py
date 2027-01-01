"""Lineage tracing, the per-split leak check, verification and suggested fixes."""

from __future__ import annotations

import itertools
import pickle
import sys
import warnings
from collections import Counter

import numpy as np

from . import _fingerprint as fp
from . import _rows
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
    def __init__(self, name, estimator, search, site, wrapper=None):
        self.name = name
        self.estimator = estimator
        self.search = search
        self.site = site
        self.wrapper = wrapper  # a scikit-learn estimator that ran the search inside its fit


# Modules whose fit only passes data on (pipelines, composition, the fit decorator).
_PASS_ON_MODULES = ("sklearn.model_selection", "sklearn.pipeline", "sklearn.compose", "sklearn.base")


def _wrapping_estimator(frame):
    """The innermost scikit-learn estimator whose fit (outside ``frame``) started the search.

    For example RidgeCV(cv=5).fit runs a GridSearchCV internally; the finding
    should name RidgeCV, the estimator the user called.
    """
    from sklearn.base import BaseEstimator

    f = frame.f_back
    while f is not None:
        module = f.f_globals.get("__name__", "") or ""
        if (
            module.startswith("sklearn.")
            and not module.startswith(_PASS_ON_MODULES)
            and f.f_code.co_name == "fit"
        ):
            obj = f.f_locals.get("self")
            if isinstance(obj, BaseEstimator):
                return obj
        if not module.startswith(("sklearn", "foldleak")):
            return None
        f = f.f_back
    return None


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
    wrapper = _wrapping_estimator(f)
    if wrapper is not None:
        return _Entry(f"{type(wrapper).__name__}.fit", estimator, search, user_call_site(f), wrapper)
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


def _leaked(F: Counter, a_test: Counter, a_train: Counter) -> tuple[int, int]:
    """The fewest and the most test rows the fit can have seen, counting multiplicity.

    A value that occurs in the fit k times can only be credited to test rows
    once the training rows' copies of the same value are used up; so identical
    rows that sit legitimately in both training and test do not count.
    """
    fewest = most = 0
    for f, n_test in a_test.items():
        if f is SYNTHETIC:
            continue
        n_fit = F.get(f, 0)
        fewest += min(n_test, max(0, n_fit - a_train.get(f, 0)))
        most += min(n_test, n_fit)
    return fewest, most


def _resample_overlap(rec, a_test: Counter, a_train: Counter) -> tuple[int, int, int]:
    """For a resampler in the lineage, count three ways a split's test rows are tied to training.

    Returns (test rows with resampler-made copies among the training rows,
    test rows of the oversampled classes while training holds synthetic rows,
    synthetic test rows while training holds rows of the oversampled classes).
    Which input rows a synthetic row was interpolated from is not recorded, so
    the last two count rows that could have been involved: rows of the
    classes the resampler grew.
    """
    sources = rec.sources if rec.sources is not None else rec.counter
    n_synth_train = a_train.get(SYNTHETIC, 0)
    train_sources = sum(
        min(n, sources.get(f, 0)) for f, n in a_train.items() if f is not SYNTHETIC
    )
    copies = possible = 0
    for f, n_test in a_test.items():
        if f is SYNTHETIC:
            continue
        n_train = a_train.get(f, 0)
        excess = n_train + n_test - rec.counter.get(f, 0)
        dup = min(n_test, excess) if n_train > 0 and excess > 0 else 0
        src = min(n_test, sources.get(f, 0)) if n_synth_train > 0 else 0
        copies += dup
        possible += max(0, min(n_test, max(dup, src)) - dup)
    synthetic_test = a_test.get(SYNTHETIC, 0) if train_sources > 0 else 0
    return copies, possible, synthetic_test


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


def _keep_rows(rec, remove: Counter) -> np.ndarray:
    left = Counter(remove)
    keep = []
    for j, f in enumerate(rec.fps.tolist()):
        if left.get(f, 0) > 0:
            left[f] -= 1
        else:
            keep.append(j)
    return np.asarray(keep, dtype=np.intp)


def _verify(rec, removals: list):
    """Re-fit copies of the transformer to see whether what it learns depends on the rows (and y).

    One copy is fitted on all rows the original saw; then, split by split (every
    split whose test rows the fit saw), one copy on that split's training rows
    only, stopping at the first split where the learned attributes differ. If
    they are equal for every split, the fit learned nothing from the test rows
    (for example PolynomialFeatures, which only records the number of columns)
    and nothing is reported. If ``y`` was passed, a copy fitted with ``y``
    shuffled tells supervised from unsupervised fits. Returns (data_dependent,
    y_dependent); when a copy cannot be fitted the answer is the conservative
    (True, y was passed).
    """
    conservative = (True, rec.y_passed)
    if not STORE.verify or rec.template is None or rec.X is None:
        return conservative
    cache = rec.cache
    saved = LOCAL.suspended
    LOCAL.suspended = True
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if "full" not in cache:
                cache["full"] = _fit_state(rec.template, rec.X, rec.y)
            full = cache["full"]
            dependent = False
            for remove in removals:
                key = frozenset(remove.items())
                if key not in cache:
                    keep = _keep_rows(rec, remove)
                    if len(keep) == 0:
                        cache[key] = True
                    else:
                        part = _fit_state(
                            rec.template, _take(rec.X, keep), _take(rec.y, keep)
                        )
                        cache[key] = not _values_equal(full, part)
                if cache[key]:
                    dependent = True
                    break
            if not dependent:
                return (False, False)
            if not rec.y_passed:
                return (True, False)
            if "y" not in cache:
                again = _fit_state(rec.template, rec.X, rec.y)
                if not _values_equal(full, again):
                    cache["y"] = True  # not deterministic: cannot tell, assume y matters
                else:
                    perm = np.random.default_rng(0).permutation(len(rec.fps))
                    shuffled = _take(rec.y, perm)
                    if hasattr(shuffled, "set_axis") and hasattr(rec.y, "index"):
                        shuffled = shuffled.set_axis(rec.y.index)
                    other = _fit_state(rec.template, rec.X, shuffled)
                    cache["y"] = not _values_equal(full, other)
            return (True, cache["y"])
    except Exception:
        return conservative
    finally:
        LOCAL.suspended = saved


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
    if entry.wrapper is not None:
        wrapped = f"make_pipeline({', '.join(steps + [_compact(entry.wrapper)])})"
        lines.append(f"{wrapped}.fit(X, y)")
    elif entry.search is not None:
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
        if LOCAL.folds:  # scikit-learn would take an error here for a failed fit
            LOCAL.pending.extend(new_findings)
            return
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
    passthrough = STORE.passthrough_for(X)
    if not edges and not passthrough:
        return
    memo: dict = {}
    by_fp = {}
    for f in set(fps.tolist()):
        anc = _ancestors(f, edges, memo, set())
        via = passthrough.get(f)
        if via:
            anc = {r: set(s) for r, s in anc.items()}
            for r in via:
                anc.setdefault(r, set()).add(f)
        by_fp[f] = anc
    row_anc = [by_fp[f] for f in fps.tolist()]
    involved = set()
    for anc in by_fp.values():
        involved.update(anc)
    recs = [records[r] for r in involved if r in records]
    if not recs:
        return
    chain = sorted(recs, key=lambda r: r.seq)
    candidates = [r for r in recs if not r.stateless and not (r.is_sampler and r.n_created == 0)]
    if not candidates:
        return
    cand_ids = [r.id for r in candidates]

    per_rec: dict = {r.id: [] for r in candidates}
    removals: dict = {r.id: [] for r in candidates}
    details: dict = {}
    for k, (train, test) in enumerate(splits, start=1):
        a_test = _per_fold_counts(row_anc, test, cand_ids)
        a_train = _per_fold_counts(row_anc, train, cand_ids)
        for rec in candidates:
            if rec.is_sampler:
                copies, possible, synth_test = _resample_overlap(
                    rec, a_test[rec.id], a_train[rec.id]
                )
                seen = copies + possible + synth_test
                detail = (copies, possible, synth_test, a_train[rec.id].get(SYNTHETIC, 0))
            else:
                seen, most = _leaked(rec.counter, a_test[rec.id], a_train[rec.id])
                detail = most
            seen = min(seen, len(test))
            if seen > 0:
                per_rec[rec.id].append(FoldOverlap(k, seen, len(test)))
                details.setdefault(rec.id, detail)
                if not rec.is_sampler:
                    removals[rec.id].append(_removal(rec, a_test[rec.id], a_train[rec.id]))

    sampler_in_chain = any(r.is_sampler for r in chain)
    new = []
    for rec in sorted(candidates, key=lambda r: r.seq):
        folds = per_rec[rec.id]
        if not folds:
            continue
        if rec.is_sampler:
            supervised = True
        else:
            dependent, y_dependent = _verify(rec, removals[rec.id])
            if not dependent:
                continue
            supervised = y_dependent if STORE.verify else rec.y_passed
        first = folds[0]
        if rec.is_sampler:
            copies, possible, synth_test, n_synth = details[rec.id]
            parts = []
            if copies:
                parts.append(
                    f"{copies} of the {first.test_rows} rows in test fold {first.fold} have copies "
                    "among the training rows of that split"
                )
            if possible:
                parts.append(
                    f"{possible} of the {first.test_rows} rows in test fold {first.fold} belong to "
                    f"the oversampled class(es) and could have been used to make the {n_synth} "
                    "synthetic training rows of that split"
                )
            if synth_test:
                parts.append(
                    f"{synth_test} of the {first.test_rows} rows in test fold {first.fold} are "
                    "synthetic rows that could have been made from training rows of that split"
                )
            what = (
                f"{rec.cls_name} resampled at {rec.site.short} created {rec.n_created} rows "
                f"from the {len(rec.fps)} rows it saw; " + "; ".join(parts)
                + " (supervised: resampling uses y)"
            )
            kind = "resampled-before-evaluation"
        else:
            tag = "supervised: the fit used y" if supervised else "unsupervised"
            what = (
                f"{rec.cls_name} fitted at {rec.site.short} saw "
                f"{_rows_text(first.rows_seen, min(details[rec.id], first.test_rows))} of the "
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


def fold_context(X, y, train, test) -> FoldContext | None:
    if X is None or train is None or test is None:
        return None
    ev = STORE.evaluation_for(X)
    if ev is None:
        fps = fp.fingerprints(X, use_cache=False)
        if fps is None:
            return None
        ev = EvalContext(X, fps, [], "cross-validation", UNKNOWN)
        STORE.remember_evaluation(ev)
    ev.y = y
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
        all_counts=np.bincount(ev.inverse, minlength=m),
        train_fps=ev.fps[train],
        train=train,
        test=test,
        ev=ev,
        n_features=fp.n_columns(X),
        fold=fold,
        n_folds=len(ev.splits),
        evaluation=ev.evaluation,
        evaluated_at=ev.evaluated_at,
    )
    if len(ev.folds) < 64:
        ev.folds[key] = ctx
    return ctx


def _rows_beyond_repeats(ctx: FoldContext, fps, table) -> tuple[int, float]:
    """Test rows that a fit must have seen if its rows are not all repeated training rows.

    A fit on n rows that holds k copies of the training rows has n - k * n_train
    rows left. If these are other rows of ``table``, no value occurs more often
    than its k * train + other copies. Repeated training rows could stay within
    the same limits, but only by chance. Returns (test rows, that chance).
    """
    values, counts = np.unique(fps, return_counts=True)
    names = table.names
    at = np.minimum(np.searchsorted(names, values), len(names) - 1)
    if not np.array_equal(names[at], values):
        return 0, 1.0
    held = np.zeros(len(names), dtype=np.int64)
    held[at] = counts
    evaluated = np.searchsorted(names, ctx.uniq)  # the table has every evaluated row
    train, test = np.zeros_like(held), np.zeros_like(held)
    train[evaluated], test[evaluated] = ctx.train_counts, ctx.test_counts
    others = np.maximum(table.counts - train, 0)
    n, n_train = int(counts.sum()), len(ctx.train_fps)
    k = max(1, -((int(others.sum()) - n) // n_train))
    left = n - k * n_train
    if left <= 0 or np.any(held > k * train + others):
        return 0, 1.0
    seen = int(np.clip(held - k * train - (others - test), 0, test).sum())
    return (seen, _rows.chance_of_repeats(others, left)) if seen else (0, 1.0)


_MANY = 10


def _test_rows_seen(ctx: FoldContext, X, fps, frame) -> tuple[int, int, dict]:
    """The fewest and the most test rows a fit inside a fold can have seen.

    More copies of a value than the training rows hold prove nothing by
    themselves: a bootstrap or an oversampler repeats training rows, and
    filling gaps can turn a training row into the value of a test row. Proof is:

    - a test value that no training row has and that is no changed training row;
    - rows taken from data that existed before the fold, the evaluated data or
      what it was taken from, known by their origin, their labels, their
      order, or as a changed copy of that data;
    - row counts that repeats of training rows cannot explain, but rows of that
      data can (``_rows_beyond_repeats``).

    Also returns the evidence that one fold alone does not settle, by table.
    """
    values, counts = np.unique(fps, return_counts=True)
    pos = np.searchsorted(ctx.uniq, values)
    evaluated = ctx.uniq[np.minimum(pos, len(ctx.uniq) - 1)] == values
    test, train = np.zeros_like(counts), np.zeros_like(counts)
    test[evaluated], train[evaluated] = ctx.test_counts[pos[evaluated]], ctx.train_counts[pos[evaluated]]
    if not np.any((test > 0) & (counts > train)):
        return 0, 0, {}
    at_most = np.minimum(test, counts)
    most = int(at_most.sum())
    ev = ctx.ev
    own = _rows.evaluated_table(ev)

    shared = _rows.rows_by_origin(X, fps, ev.X, ev.fps)
    if shared is not None:
        seen = int(np.count_nonzero(shared[ctx.test]))
        return seen, seen, {}
    original = _rows.before_shuffling(X)
    if original is not None:  # easier to recognise in its own order
        X, fps = original, fp.fingerprints(original)
    weak: dict = {}
    labelled = _rows.rows_by_label(ctx, X)
    if labelled is not None and (labelled >= 0).any():
        same = _rows.seen_by_label(ctx, own, X, fps, labelled)
        if same is not None:
            if same[0] == 0 or same[1] < _rows.RULED_OUT:
                return same[0], same[0], {}
            weak["labels"] = (*same, same[0])
    changed = _rows.changed_training_rows(ctx, X, fps)
    if changed is not None and len(changed):
        ctx.made.append(np.unique(changed))
        if len(fps) == len(ctx.train):
            return 0, 0, {}

    unseen = (test > 0) & (train == 0)
    if ctx.made:
        unseen &= ~np.isin(values, np.concatenate(ctx.made))
    if unseen.any():
        only_test = (ctx.train_counts == 0) & (ctx.test_counts > 0)
        like, removed = _rows.rows_like_changed_ones(ctx, X, ctx.uniq[only_test])
        unseen &= ~np.isin(values, ctx.uniq[only_test][like])
    seen = int(at_most[unseen].sum())
    if seen and not evaluated.all():
        # Training rows changed by hand can equal a few of the test rows, not all of them.
        if ctx.made_unknown or np.count_nonzero(unseen) < max(_MANY, np.count_nonzero(~like & ~removed)):
            seen = 0

    repeated = _rows.in_training_order(fps, ctx.train_fps)
    arrays = _rows.outside_arrays(ctx, frame)
    rest, found = None, []
    for table in itertools.chain([own], _rows.outside_tables(ctx, arrays)):
        if table is not own:
            by_origin = _rows.seen_by_origin(ctx, table, X, fps)
            if by_origin is not None and (by_origin or table.exact):
                return by_origin, by_origin if table.exact else most, {}
        elif not repeated:
            rest = _rows.without_other_data(ctx, arrays, fps)
        for kind, (from_table, chance) in _signs(ctx, table, X, fps, rest, arrays, repeated):
            if from_table > 0:
                if chance < _rows.RULED_OUT:
                    return max(seen, from_table), most, {}
                found.append((chance, kind, id(table), from_table))
    if seen or found:
        outside, other = _rows.other_data(ctx, arrays, X, fps)
        if original is None and _rows.is_unrelated(ctx, X, other):
            seen = 0
        # Such data is the same in every fold: a likeness to the evaluated data is one coincidence.
        for chance, kind, table, rows in sorted(found):
            if table not in weak and not (outside and kind in ("counts", "order", "changed")):
                weak[table] = (rows, chance, most)
    return seen, most, weak


def _signs(ctx: FoldContext, table, X, fps, rest, arrays, repeated):
    """Every kind of evidence that the fit got rows of ``table``: (kind, (test rows, chance))."""
    yield "order", _rows.seen_in_order(ctx, table, fps)
    if not repeated:
        yield "counts", _rows_beyond_repeats(ctx, fps, table)
    if rest is not None:
        yield "order of the rest", _rows.seen_in_order(ctx, table, rest)
        yield "counts of the rest", _rows_beyond_repeats(ctx, rest, table)
    yield "numbers", _rows.seen_by_numbers(ctx, table, fps, arrays)
    if not repeated:
        yield "changed", _rows.seen_in_changed_copy(ctx, table, X, fps)


def _settled_by_folds(ctx: FoldContext, where, weak: dict) -> list:
    """Combine the weak evidence of one line of code over the folds of an evaluation.

    Repeated training rows may look like the whole data in one fold by chance,
    not in every fold. Only if every fit of that line did, the chances are
    multiplied. A fold whose test rows have the same values as those of the
    fold before adds nothing: the same repeats, drawn with a fixed seed, would
    fit both. Returns [(fold, test rows seen, most)], or [] if undecided.
    """
    with STORE.lock:
        known = ctx.ev.weak.setdefault(where, {table: {} for table in weak})
        for table, folds in list(known.items()):
            if table not in weak:
                del known[table]
                continue
            before = folds.get(ctx.fold)
            if before is None or weak[table][1] > before[1]:
                folds[ctx.fold] = (*weak[table], ctx.test_counts.tobytes())
            chance, previous = 1.0, None
            for _, by_chance, _, rows in folds.values():
                if rows != previous:
                    chance *= by_chance
                previous = rows
            if chance < _rows.RULED_OUT:
                return [(fold, seen, most) for fold, (seen, _, most, _) in folds.items()]
    return []


def _rows_text(seen: int, most: int) -> str:
    """The number of test rows seen, marked when copies among the training rows hide more."""
    return f"at least {seen}" if seen < most else str(seen)


def check_fit_in_fold(ctx: FoldContext, name, est, X, in_fps, y_passed, site: CallSite, frame) -> None:
    if len(in_fps) == 0:
        return
    # A pipeline and its first step are fitted on the same rows: look at them once.
    if ctx.last is None or ctx.last[0] is not in_fps:
        ctx.last = (in_fps, _test_rows_seen(ctx, X, in_fps, frame))
    seen, most, weak = ctx.last[1]
    rows_by_fold = [(ctx.fold, seen, most)] if seen > 0 else []
    if not rows_by_fold:
        rows_by_fold = _settled_by_folds(ctx, (type(est).__name__, site), weak)
    if not rows_by_fold or (name != "fit_resample" and is_stateless(est)):
        return
    fold, seen, most = rows_by_fold[0]
    n_test = len(ctx.ev.splits[fold - 1][1]) if fold else len(ctx.test)
    supervised = y_passed or name == "fit_resample"
    tag = "supervised: the fit used y" if supervised else "unsupervised"
    fold_text = f"fold {fold}" if fold is not None else "a fold"
    message = (
        f"{type(est).__name__} fitted at {site.short} during {fold_text} of {ctx.evaluation} "
        f"saw {_rows_text(seen, most)} of the {n_test} rows in that test fold ({tag}). "
        f"Evaluated by {ctx.evaluation} at {ctx.evaluated_at.short}."
    )
    fix = (
        f"# Inside fit(), {type(est).__name__} must be fitted only on the X passed to fit();\n"
        "# do not fit it on data captured from outside, such as a global array."
    )
    key = ("during", type(est).__name__, site, ctx.evaluation, ctx.evaluated_at)
    overlaps = [
        FoldOverlap(k or 0, rows, len(ctx.ev.splits[k - 1][1]) if k else n_test)
        for k, rows, _ in rows_by_fold
    ]
    with STORE.lock:
        existing = STORE.finding_index.get(key)
        if existing is not None:
            known = {o.fold for o in existing.folds}
            existing.folds.extend(o for o in overlaps if o.fold not in known)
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
        folds=overlaps,
        n_folds=ctx.n_folds,
        message=message,
        fix=fix,
        fitted_at_path=site.filename,
        evaluated_at_path=ctx.evaluated_at.filename,
    )
    if _add_finding(key, finding):
        _emit([finding])
