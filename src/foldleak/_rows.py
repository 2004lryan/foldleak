"""Which rows of data that existed before a fold a fit inside that fold was given.

Equal values alone cannot tell a test row from a repeated training row. Two
things can: where the rows come from and the order they are in. Every function
here compares the input of a fit with a *table*, an array that existed before
the fold: the evaluated data, or a larger array it was taken from.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from . import _fingerprint as fp
from ._callsite import _is_library
from ._state import STORE

RULED_OUT = 1e-4  # a coincidence less likely than this is not considered


@dataclass(eq=False)
class Table:
    X: Any  # weak reference
    fps: np.ndarray
    surprise: np.ndarray  # how unpredictable each row is, in nats
    where: np.ndarray | None  # the table row of each evaluated row; None: contained, rows unknown


def _surprise(fps) -> np.ndarray:
    """-log of the chance to guess each row from how often it occurs and from its neighbours.

    Rows of sorted data are easy to guess from the row before or after, so a
    sorted copy of other rows agrees with them for no reason; such rows count
    for nothing. Each row is left out of the counts it is judged by.
    """
    _, codes, counts = np.unique(fps, return_inverse=True, return_counts=True)
    share = counts[codes] / len(codes)
    chance = share.copy()
    if len(codes) > 1:
        pairs = codes[:-1].astype(np.int64) * len(counts) + codes[1:]
        _, inverse, n_pairs = np.unique(pairs, return_inverse=True, return_counts=True)
        others = n_pairs[inverse] - 1
        after = (others + share[1:]) / counts[codes[:-1]]
        before = (others + share[:-1]) / counts[codes[1:]]
        chance[1:] = np.maximum(chance[1:], after)
        chance[:-1] = np.maximum(chance[:-1], before)
    return -np.log(np.minimum(chance, 1.0))


def evaluated_table(ev) -> Table:
    """The evaluated data itself."""
    if ev.table is None:
        ev.table = Table(lambda: ev.X, ev.fps, _surprise(ev.fps), np.arange(len(ev.fps)))
    return ev.table


# --------------------------------------------------------------------------- rows known exactly


def _shared_rows(part, whole) -> np.ndarray | None:
    """Row numbers in ``whole`` of the rows of ``part`` (-1: not in it) if both view the same memory."""
    if not (isinstance(part, np.ndarray) and isinstance(whole, np.ndarray)):
        return None
    if part.ndim != 2 or whole.ndim != 2 or part.dtype != whole.dtype:
        return None
    if part.shape[1] != whole.shape[1] or part.strides[1] != whole.strides[1]:
        return None
    step = whole.strides[0]
    if step == 0:
        return None
    start = part.__array_interface__["data"][0] - whole.__array_interface__["data"][0]
    row, rest = np.divmod(start + np.arange(len(part)) * part.strides[0], step)
    known = (rest == 0) & (row >= 0) & (row < len(whole))
    if not known.any() and (part.base is None or part.base is not whole.base):
        return None
    return np.where(known, row, -1)


def _rows_taken(X, n: int, source) -> np.ndarray | None:
    """Row numbers in ``source`` of the ``n`` rows of ``X`` (-1: from elsewhere), None if unknown."""
    rows = np.arange(n)
    for _ in range(8):
        if X is source:
            return rows
        shared = _shared_rows(X, source)
        if shared is not None:
            return np.where(rows >= 0, shared[rows], -1)
        step = STORE.taken_from(X)
        if step is None:
            return None
        X, idx = step
        rows = idx[rows]
    return None


# --------------------------------------------------------------------------- rows in order


def _windows(fps, width: int) -> np.ndarray:
    """A hash of every ``width`` consecutive rows."""
    values = fps.view(np.uint64)
    base = np.uint64(0x9E3779B97F4A7C15)  # odd, so it has an inverse modulo 2**64
    inverse = np.uint64(pow(int(base), -1, 2**64))
    n = len(values)
    with np.errstate(over="ignore"):
        powers = np.cumprod(np.full(n, base, dtype=np.uint64))
        undo = np.cumprod(np.full(n, inverse, dtype=np.uint64))
        total = np.concatenate([np.zeros(1, dtype=np.uint64), np.cumsum(values * powers)])
        return ((total[width:] - total[: n - width + 1]) * undo[: n - width + 1]).view(np.int64)


def in_training_order(run, train_fps) -> bool:
    """Whether the training rows, in order and started over at the end, contain ``run``."""
    if len(train_fps) == 0:
        return False
    cycle = np.resize(train_fps, len(train_fps) + len(run))
    return bool(np.isin(_windows(run, len(run)), _windows(cycle, len(run)))[0])


_MAX_OFFSETS = 64


def _rows_in_order(fps, table: Table, surprise, train_fps) -> tuple[np.ndarray, float]:
    """Which rows of ``table`` the fit input holds as a copy of a stretch of the table.

    ``surprise`` is 0 but for the table's test rows: training rows come in this
    order anyway, so only the test rows of a stretch are evidence. Together they
    must be less likely than ``RULED_OUT`` to agree by coincidence, over all
    the places where they could have. A stretch that the training rows
    themselves contain (a design that repeats in a fixed order) is none.

    Also returns the chance of a coincidence. It is above ``RULED_OUT`` when
    the whole table, or a stretch that is the whole fit input, has been found
    but has too few test rows to settle it.
    """
    n, size = len(fps), len(table.fps)
    copied = np.zeros(size, dtype=bool)
    maybe, chance = copied, 1.0
    if surprise.sum() < 0.1:
        return copied, 1.0
    need = np.log(n * size)
    width = int(np.ceil(need / max(table.surprise.mean(), 1e-9)))
    width = min(max(width, 1), n, size)
    ours, theirs = _windows(fps, width), _windows(table.fps, width)
    known, first = np.unique(theirs, return_index=True)
    at = np.minimum(np.searchsorted(known, ours), len(known) - 1)
    hit = np.flatnonzero(known[at] == ours)
    if len(hit) == 0:
        return copied, 1.0
    offsets, n_hits = np.unique(first[at[hit]] - hit, return_counts=True)
    evidence = np.concatenate([[0.0], np.cumsum(surprise)])
    for offset in offsets[np.argsort(-n_hits, kind="stable")[:_MAX_OFFSETS]].tolist():
        low, high = max(0, offset), min(size, n + offset)
        same = np.concatenate([[False], table.fps[low:high] == fps[low - offset : high - offset], [False]])
        edges = np.flatnonzero(same[1:] != same[:-1]) + low
        starts, stops = edges[::2], edges[1::2]
        whole = stops - starts == min(n, size)
        places = np.where(whole, abs(n - size) + 1, n * size)
        agree = places * np.exp(evidence[starts] - evidence[stops])
        for i in np.flatnonzero((agree < RULED_OUT) | (whole & (agree < chance))).tolist():
            start, stop = int(starts[i]), int(stops[i])
            if in_training_order(table.fps[start:stop], train_fps):
                continue
            if agree[i] < RULED_OUT:
                copied[start:stop] = True
            else:
                maybe, chance = np.zeros(size, dtype=bool), float(agree[i])
                maybe[start:stop] = True
    return (copied, 0.0) if copied.any() else (maybe, chance)


def _pieces(fps, train_fps):
    """The fit input, and what is left of it when the training rows were put before or after."""
    yield fps
    n = len(train_fps)
    if n and len(fps) > n:
        if np.array_equal(fps[:n], train_fps):
            yield fps[n:]
        if np.array_equal(fps[-n:], train_fps):
            yield fps[:-n]


# --------------------------------------------------------------------------- test rows seen


def seen_from(ctx, table: Table, X, fps) -> tuple[int, bool, float]:
    """(test rows the fit got from ``table`` at least, whether that is exact, chance of an error)."""
    test = ctx.test
    source = table.X()
    rows = _rows_taken(X, len(fps), source) if source is not None else None
    if rows is not None:
        known = rows >= 0
        if not np.array_equal(table.fps[rows[known]], fps[known]):
            return 0, False, 1.0  # changed in place since
        copied = np.zeros(len(table.fps), dtype=bool)
        copied[rows[known]] = True
        exact, chance = table.where is not None, 0.0
    else:
        if table.where is not None:
            surprise = np.zeros(len(table.fps))
            surprise[table.where[test]] = table.surprise[table.where[test]]
            surprise[table.where[ctx.train]] = 0.0
        else:
            surprise = table.surprise * (len(test) / len(table.fps))
        copied, chance, exact = np.zeros(len(table.fps), dtype=bool), 1.0, False
        for piece in _pieces(fps, ctx.train_fps):
            found, agree = _rows_in_order(piece, table, surprise, ctx.train_fps)
            if (
                source is ctx.ev.X
                and np.array_equal(piece, table.fps[test])
                and not in_training_order(piece, ctx.train_fps)
            ):
                # the test rows alone, which need not be a stretch of the evaluated data
                found[test] = True
                agree = float(np.exp(-surprise[test].sum()))
            if agree < chance:
                copied, chance = found, agree
    if table.where is not None:
        return int(copied[table.where[test]].sum()), exact, chance
    # Which copies of a value were evaluated is unknown: assume the fit missed those.
    missed = table.fps[~copied]
    missed = missed[np.isin(missed, ctx.uniq)]
    missing = np.bincount(np.searchsorted(ctx.uniq, missed), minlength=len(ctx.uniq))
    return int(np.maximum(ctx.test_counts - missing, 0).sum()), False, chance


# --------------------------------------------------------------------------- outside tables


def _outside_values(frame):
    """Objects that existed before the fold: globals, captured variables, callers' variables."""
    from sklearn.base import BaseEstimator

    from ._hooks import _run_in_fold

    in_fold = True
    modules = set()
    while frame is not None:
        if frame.f_code is _run_in_fold.__code__:
            in_fold = False
        elif not _is_library(frame):
            if id(frame.f_globals) not in modules:
                modules.add(id(frame.f_globals))
                yield from list(frame.f_globals.values())
            names = frame.f_locals
            if not in_fold:
                yield from list(names.values())
            else:
                yield from [names[name] for name in frame.f_code.co_freevars if name in names]
                arguments = frame.f_code.co_varnames[:1]
                owner = names.get(arguments[0]) if arguments else None
                if isinstance(owner, BaseEstimator):
                    # Parameters were there before the fold; other attributes may be set by fit.
                    yield from [getattr(owner, name, None) for name in owner._get_param_names()]
        frame = frame.f_back


def _is_array(item) -> bool:
    if isinstance(item, np.ndarray):
        return item.ndim in (1, 2)
    return all(hasattr(type(item), a) for a in ("iloc", "index")) or sparse.issparse(item)


def outside_arrays(frame) -> list:
    """Arrays and DataFrames among these objects, also one level down in a dict, list or tuple."""
    found = {}
    for value in _outside_values(frame):
        if isinstance(value, dict):
            inner = list(value.values())
        elif isinstance(value, (list, tuple)) and len(value) <= 64:
            inner = value
        else:
            inner = (value,)
        for item in inner:
            if _is_array(item):
                found.setdefault(id(item), item)
    return list(found.values())


def _same_columns(ctx, X) -> bool:
    return len(X.shape) == 2 and fp.n_columns(X) == ctx.n_features and X is not ctx.ev.X


def outside_tables(ctx, arrays):
    """The arrays that the evaluated rows were taken from."""
    ev = ctx.ev
    for X in arrays:
        if not _same_columns(ctx, X) or X.shape[0] < len(ev.fps):
            continue
        hit = ev.tables.get(id(X))
        if hit is None or hit[0]() is not X:
            try:
                hit = (weakref.ref(X), _table(ev, X, arrays))
            except TypeError:
                continue
            ev.tables[id(X)] = hit
        if hit[1] is not None:
            yield hit[1]


def _table(ev, X, arrays) -> Table | None:
    fps = fp.fingerprints(X, use_cache=False)
    if fps is None:
        return None
    where = _evaluated_rows_in(ev, X, fps, arrays)
    if where is None and not (
        _contains(ev.fps, fps) or _contains_labelled(ev, fps, arrays) or _split_in_two(ev, fps, arrays)
    ):
        return None
    return Table(weakref.ref(X), fps, _surprise(fps), where)


def _evaluated_rows_in(ev, X, fps, arrays) -> np.ndarray | None:
    """The row of ``X`` that each evaluated row was taken from, if that is known.

    Known from a shared memory block, from train_test_split and the like, from
    the labels of a DataFrame, or from the array of row numbers or the mask
    used to select the rows.
    """
    n = len(ev.fps)
    where = _rows_taken(ev.X, n, X)
    if where is None and hasattr(X, "index") and hasattr(ev.X, "index") and X.index.is_unique:
        where = X.index.get_indexer(ev.X.index)
    if where is not None and np.all(where >= 0) and np.array_equal(fps[where], ev.fps):
        return where
    wanted = _windows(ev.fps, n)[0]
    for rows in arrays:
        if not isinstance(rows, np.ndarray) or rows.ndim != 1 or not n <= len(rows) <= len(fps):
            continue
        if rows.dtype == bool:
            rows = np.flatnonzero(rows)
        if len(rows) < n or rows.dtype.kind not in "iu" or rows.min() < 0 or rows.max() >= len(fps):
            continue
        start = np.flatnonzero(_windows(fps[rows], n) == wanted)
        if len(start):
            return rows[start[0] : start[0] + n]
    return None


def _contains(ours, theirs) -> bool:
    """Whether ``ours`` were taken from ``theirs``, rather than equal to some of them.

    ``theirs`` must hold every row at least as often, and for an unrelated
    table this must be unlikely: to hold them at all, or in the same order.
    """
    covered, chance = _covered(ours, theirs)
    return covered and (chance < RULED_OUT or _chance_in_order(ours, theirs) < RULED_OUT)


def _contains_labelled(ev, fps, arrays) -> bool:
    """As ``_contains``, for the rows together with their labels.

    The labels are ``y`` of the evaluation and, for the table, any array of the
    same length; few different rows leave a doubt that the labels can remove.
    """
    labels = fp.fingerprints(ev.y, use_cache=False)
    if labels is None or len(labels) != len(ev.fps):
        return False
    ours = _windows(np.column_stack([ev.fps, labels]).ravel(), 2)[::2]
    for other in arrays:
        if other.shape not in ((len(fps),), (len(fps), 1)):
            continue
        labels = fp.fingerprints(other, use_cache=False)
        if labels is not None and _contains(ours, _windows(np.column_stack([fps, labels]).ravel(), 2)[::2]):
            return True
    return False


def _split_in_two(ev, fps, arrays) -> bool:
    """Whether the table is the evaluated rows and a second array, such as a hold-out set."""
    for rest in arrays:
        if rest.shape != (len(fps) - len(ev.fps), fp.n_columns(ev.X)):
            continue
        other = fp.fingerprints(rest, use_cache=False)
        if other is None or not np.array_equal(np.sort(np.concatenate([ev.fps, other])), np.sort(fps)):
            continue
        if chance_of_repeats(np.unique(other, return_counts=True)[1], len(other)) < RULED_OUT:
            return True
    return False


def chance_of_repeats(room, n_draws: int) -> float:
    """Upper bound on the chance that ``n_draws`` random rows stay within ``room``.

    ``room`` holds the most copies allowed of each value. The bound holds for
    rows drawn independently with any probabilities per value, also the ones
    that fit ``room`` best. Draws that fill ``room`` have a multinomial chance,
    largest for probabilities proportional to ``room``. For fewer draws, with
    S_t(x) = sum of x**j / j! for j <= t and expected counts x_v summing to s,
    the chance is at most n! * prod_v S_t(x_v) / s**n for every s (Chernoff
    bound of the multinomial). Taking s = n / mu and the largest
    S_t(x) * exp(-mu * x) for each value removes the unknown probabilities; the
    best mu on a grid is used.
    """
    from scipy.special import gammaln, pdtr  # S_t(x) = exp(x) * pdtr(t, x)

    t, cells = np.unique(room[room > 0], return_counts=True)
    if int(t @ cells) == n_draws:
        per_value = t * np.log(t / n_draws) - gammaln(t + 1)
        return float(np.exp(gammaln(n_draws + 1) + per_value @ cells))
    mu = np.linspace(0.02, 0.98, 49)[:, None]
    mu = mu[pdtr(t, t / mu).min(axis=1) > 0]  # the rest would underflow
    if len(mu) == 0:
        return 1.0
    low, high = np.zeros((len(mu), len(t))), t / mu
    for _ in range(40):  # S_t(x) * exp(-mu * x) peaks where S_(t-1)(x) / S_t(x) = mu
        x = (low + high) / 2
        before_peak = pdtr(t - 1, x) > mu * pdtr(t, x)
        low, high = np.where(before_peak, x, low), np.where(before_peak, high, x)
    peaks = ((1 - mu) * x + np.log(pdtr(t, x))) @ cells
    log_bounds = gammaln(n_draws + 1) + peaks + n_draws - n_draws * np.log(n_draws / mu[:, 0])
    return float(np.exp(min(0.0, log_bounds.min())))


def _covered(ours, theirs) -> tuple[bool, float]:
    """Whether ``theirs`` has every value at least as often, and the chance of that.

    The chance is an upper bound for independent rows with the pooled
    frequencies: counts of a multinomial are negatively dependent, so the
    chance that all are large enough is at most the product.
    """
    from scipy.special import bdtrc

    values, inverse = np.unique(np.concatenate([ours, theirs]), return_inverse=True)
    a = np.bincount(inverse[: len(ours)], minlength=len(values))
    b = np.bincount(inverse[len(ours) :], minlength=len(values))
    if np.any(a > b):
        return False, 1.0
    used = a > 0
    share = (a + b)[used] / (len(ours) + len(theirs))
    with np.errstate(divide="ignore"):
        log_chance = np.log(bdtrc(a[used] - 1, len(theirs), share)).sum()
    return True, float(np.exp(log_chance))


def _chance_in_order(ours, theirs) -> float:
    """The chance that unrelated rows hold ``ours`` in order, with gaps; 1 if ``theirs`` does not.

    Waiting for the next row of ``ours`` takes a geometric number of rows, so
    this is a Chernoff bound on a sum of geometric waiting times.
    """
    left = iter(ours.tolist())
    wanted = next(left, None)
    for value in theirs.tolist():
        if value == wanted:
            wanted = next(left, None)
            if wanted is None:
                break
    if wanted is not None:
        return 1.0
    chance = np.exp(-_surprise(ours))
    z = np.linspace(0.01, 0.99, 99)[:, None]
    bound = np.log(chance * z / (1 - (1 - chance) * z)).sum(axis=1) - len(theirs) * np.log(z[:, 0])
    return float(np.exp(min(0.0, bound.min())))


def only_unrelated(ctx, arrays, fps) -> bool:
    """Whether the fit got an array of other data that has some rows equal to test rows.

    That is an array from outside the fold, alone or next to the training
    rows, that shares no more rows with the evaluated data than unrelated rows
    would.
    """
    pieces = list(_pieces(fps, ctx.train_fps))
    lengths = {len(piece) for piece in pieces}
    for X in arrays:
        if not _same_columns(ctx, X) or X.shape[0] not in lengths:
            continue
        other = fp.fingerprints(X, use_cache=False)
        if other is not None and any(np.array_equal(piece, other) for piece in pieces):
            return not _related(ctx, other)
    return False


def _related(ctx, other) -> bool:
    from scipy.special import pdtrc

    ev = ctx.ev
    table = evaluated_table(ev)
    if _contains(other, ev.fps) or _contains(ev.fps, other):
        return True
    if _rows_in_order(other, table, table.surprise, ctx.train_fps[:0])[1] < RULED_OUT:
        return True
    # Rows that only the test part has: how many would unrelated rows hit? A value that occurs
    # once is expected again 2 * (values seen twice) / (values seen once) times (Good-Turing);
    # one more value seen twice allows for the error of that estimate.
    counts = ctx.all_counts
    once, twice = np.count_nonzero(counts == 1), np.count_nonzero(counts == 2)
    again = np.where(counts == 1, min(1.0, 2 * (twice + 1) / max(once, 1)), counts)
    only_test = (ctx.train_counts == 0) & (ctx.test_counts > 0)
    hits = np.count_nonzero(only_test & np.isin(ctx.uniq, other))
    expected = float(again[only_test].sum()) * len(other) / len(ev.fps)
    return hits > 0 and pdtrc(hits - 1, expected) < RULED_OUT
