"""Where the rows of a fit inside a fold come from.

Equal values alone cannot tell a test row from a repeated training row. Other
things can: the array the rows were taken from, the labels of a DataFrame, the
order of the rows, and how a changed row differs from the row it was made from.
Every function here compares the input of a fit with a *table*, an array that
existed before the fold: the evaluated data, or a larger array it was taken from.
"""

from __future__ import annotations

import sys
import weakref
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse

from . import _fingerprint as fp
from ._callsite import _LIBRARY_PACKAGES, _is_library
from ._state import STORE

RULED_OUT = 1e-4  # a coincidence less likely than this is not considered


@dataclass(eq=False)
class Table:
    X: Any  # weak reference
    fps: np.ndarray
    surprise: np.ndarray  # how unpredictable each row is, in nats
    where: np.ndarray | None  # the table row of each evaluated row; None: contained, rows unknown
    names: np.ndarray  # sorted distinct fingerprints
    counts: np.ndarray  # copies of each of them
    exact: bool = True  # whether ``where`` is known or the likeliest of several equal rows
    windows: dict = field(default_factory=dict)  # width -> sorted window hashes, first rows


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


def _table_of(ref, fps, where) -> Table:
    names, counts = np.unique(fps, return_counts=True)
    return Table(ref, fps, _surprise(fps), where, names, counts)


def evaluated_table(ev) -> Table:
    """The evaluated data itself."""
    if ev.table is None:
        ev.table = _table_of(lambda: ev.X, ev.fps, np.arange(len(ev.fps)))
    return ev.table


def _shape(X) -> tuple:
    """(rows, columns) of an array, DataFrame or list of rows; (rows,) for one-dimensional data."""
    shape = getattr(X, "shape", None)
    if shape is not None:
        return tuple(shape)
    return (len(X), len(X[0])) if len(X) and isinstance(X[0], (list, tuple)) else (len(X),)


# --------------------------------------------------------------------------- rows known exactly


def _base_rows(X):
    """(the array that ``X`` is a view of, the row number in it of each row of ``X``), or None.

    Where the rows of ``X`` are not rows of that array, their addresses stand in for row
    numbers: two views of one array share a row if it starts at the same address.
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2 or not isinstance(X.base, np.ndarray):
        return None
    base = X.base
    start = X.__array_interface__["data"][0] - base.__array_interface__["data"][0]
    start = start + np.arange(len(X)) * X.strides[0]
    if base.ndim == 2 and base.dtype == X.dtype and min(base.strides) > 0:
        down, across = base.strides
        if X.strides[0] % down == 0 and X.strides[1] % across == 0:
            return base, start // down if down >= across else start % across // down
    return (id(base), X.strides[1], X.shape[1]), start


_ROW_OBJECTS = ("row objects",)  # stands for an array whose row numbers are the ids of the rows


def _origins(X, n: int) -> list:
    """``X`` and the arrays its rows were taken from, each with the row number of every row."""
    rows = np.arange(n)
    out = [(X, rows)]
    for _ in range(8):
        step = STORE.taken_from(X) or _base_rows(X)
        if step is None:
            break
        X, taken = step
        rows = taken[rows]
        out.append((X, rows))
        if isinstance(X, tuple):
            break
    for X, rows in out[:]:
        if isinstance(X, list) and len(X) and isinstance(X[0], (list, tuple)):
            # Slicing or joining lists passes on the same row objects.
            out.append((_ROW_OBJECTS, np.array([id(row) for row in X])[rows]))
    return out


def _same_array(a, b) -> bool:
    return a is b or isinstance(a, tuple) and isinstance(b, tuple) and a == b


def rows_by_origin(X, fps, other, other_fps) -> np.ndarray | None:
    """Which rows of ``other`` are among the rows of ``X``, if both come from one array."""
    others = _origins(other, len(other_fps))
    for source, ours in _origins(X, len(fps)):
        for target, theirs in others:
            if not _same_array(source, target):
                continue
            if source is _ROW_OBJECTS and not np.isin(ours, theirs).all():
                continue  # some rows are copies or come from elsewhere
            order = np.argsort(ours, kind="stable")
            at = np.minimum(np.searchsorted(ours, theirs, sorter=order), len(ours) - 1)
            shared = ours[order[at]] == theirs
            if np.array_equal(fps[order[at[shared]]], other_fps[shared]):
                return shared
            return None  # changed in place since
    return None


def rows_by_label(ctx, X) -> np.ndarray | None:
    """The evaluated row with the same index label as each row of ``X`` (-1: none), for DataFrames."""
    ev = ctx.ev
    if not (hasattr(X, "iloc") and hasattr(ev.X, "iloc")):
        return None
    if ev.unique_labels is None:
        ev.unique_labels = bool(ev.X.index.is_unique)
    if not ev.unique_labels:
        return None
    try:
        return np.asarray(ev.X.index.get_indexer(X.index))
    except (TypeError, ValueError):
        return None


def seen_by_label(ctx, table: Table, X, fps, rows) -> tuple[int, float] | None:
    """(test rows that the fit holds under their own labels, the chance of a coincidence).

    None when equal labels do not mean equal rows, such as after the index was reset.
    """
    known = rows >= 0
    used = np.unique(rows[known])
    test = np.zeros(len(table.fps), dtype=bool)
    test[ctx.test] = True
    tested = used[test[used]]
    if np.array_equal(table.fps[rows[known]], fps[known]):
        if table.surprise[used].sum() < -np.log(RULED_OUT):
            return None
        return len(tested), float(np.exp(-table.surprise[tested].sum()))
    old, new = evaluated_cells(ctx.ev), _cells(X)
    if old is None or new is None or new.shape[1] != old.shape[1]:
        return None
    new, old = new[known], old[rows[known]]
    if _chance_of_changed_copy(new, old) >= RULED_OUT:
        return None
    if len(tested):
        by_order = float(np.exp(-table.surprise[tested].sum()))
        return len(tested), max(by_order, _chance_of_changed_copy(new, old, test[rows[known]]))
    ctx.made.append(np.unique(fps[known][fps[known] != table.fps[rows[known]]]))
    return 0, 0.0


# --------------------------------------------------------------------------- changed copies


def _cells(X) -> np.ndarray | None:
    """The values as float64, other than numbers as a hash; NaN where missing."""
    if sparse.issparse(X):
        return None
    if hasattr(X, "iloc"):
        import pandas as pd

        frame = X if X.ndim == 2 else X.to_frame()
        out = np.empty(frame.shape)
        for j in range(frame.shape[1]):
            column = frame.iloc[:, j]
            if column.dtype.kind in "biuf":
                out[:, j] = column.to_numpy(dtype=np.float64, na_value=np.nan)
            else:
                hashed = pd.util.hash_array(column.astype(object).to_numpy(), categorize=True)
                out[:, j] = np.where(column.isna(), np.nan, hashed.astype(np.float64))
        return out
    try:
        out = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return out.reshape(len(out), -1)


def evaluated_cells(ev) -> np.ndarray | None:
    if ev.cells is None:
        cells = _cells(ev.X)
        ev.cells = (cells,)
    return ev.cells[0]


def _chance_of_changed_copy(new, old, judged=None) -> float:
    """The chance that unrelated rows look like ``old`` row for row with some values changed.

    Any value may stand in a gap. Elsewhere a value of a column must become the
    same value wherever it occurs (clipping, rounding, recoding); otherwise the
    answer is 1. ``judged`` selects the rows that count as evidence.
    """
    if new.shape != old.shape or np.isnan(new[~np.isnan(old)]).any():
        return 1.0
    from scipy.special import gammaln

    evidence = 0.0
    for j in range(old.shape[1]):
        given = np.flatnonzero(~np.isnan(old[:, j]))
        before, after = old[given, j], new[given, j]
        if len(given) == 0:
            continue
        _, first, group = np.unique(before, return_index=True, return_inverse=True)
        if not np.array_equal(after[first][group], after):
            return 1.0
        _, group_after, counts = np.unique(after, return_inverse=True, return_counts=True)
        replaced = first[after[first] != before[first]]
        single = (np.bincount(group)[group[replaced]] == 1) & (counts[group_after[replaced]] == 1)
        if np.count_nonzero(single) > max(2, 0.02 * len(given)):
            return 1.0  # other rows, not values that were clipped or rounded to a common one
        surprise = -np.log(counts[group_after] / len(after))
        surprise[replaced] = 0.0  # any new value would do
        kept = np.count_nonzero(after[first] == before[first])
        # any choice of ``kept`` values would do as well
        choices = gammaln(len(first) + 1) - gammaln(kept + 1) - gammaln(len(first) - kept + 1)
        evidence += (surprise.sum() if judged is None else surprise[judged[given]].sum()) - choices
    return float(np.exp(-max(evidence, 0.0)))


def changed_training_rows(ctx, X, fps) -> np.ndarray | None:
    """Fingerprints of the training rows that ``X`` holds with other values, in training order.

    None when ``X`` does not start with the training rows, changed or not.
    """
    n = len(ctx.train)
    if len(fps) < n or n == 0:
        return None
    changed = fps[:n] != ctx.train_fps
    if not changed.any():
        return fps[:0]
    old = evaluated_cells(ctx.ev)
    if old is None:
        return None
    probe = ctx.train[:64]  # settles most inputs that are something else
    head = _cells(X[:64] if isinstance(X, (list, np.ndarray)) else fp.take_rows(X, np.arange(min(64, n))))
    if head is None or head.shape[1] != old.shape[1] or not _could_be_changed(head[: len(probe)], old[probe]):
        return None
    new = _cells(X)[:n]
    return fps[:n][changed] if _chance_of_changed_copy(new, old[ctx.train]) < RULED_OUT else None


def _could_be_changed(new, old) -> bool:
    for j in range(old.shape[1]):
        given = ~np.isnan(old[:, j])
        _, first, group = np.unique(old[given, j], return_index=True, return_inverse=True)
        after = new[given, j]
        if len(first) and not np.array_equal(after[first][group], after):
            return False
    return True


def seen_in_changed_copy(ctx, table: Table, X, fps) -> tuple[int, float]:
    """(test rows that ``X`` holds as a changed copy of ``table`` or its first or last rows, chance)."""
    n, size = len(fps), len(table.fps)
    if table.where is None or n > size or n <= len(ctx.test):
        return 0, 1.0
    source = table.X()
    old = evaluated_cells(ctx.ev) if source is ctx.ev.X else _cells(source) if source is not None else None
    if old is None:
        return 0, 1.0
    new = None
    is_test = np.zeros(size, dtype=bool)
    is_test[table.where[ctx.test]] = True
    is_test[table.where[ctx.train]] = False
    for start in sorted({0, size - n}):
        part = slice(start, start + n)
        if not is_test[part].any() or np.array_equal(fps, table.fps[part]):
            continue  # no test rows, or a copy without changes: see ``seen_in_order``
        if new is None:
            new = _cells(X)
        if new is None or new.shape[1] != old.shape[1]:
            return 0, 1.0
        if _could_be_changed(new[:64], old[part][:64]):
            chance = _chance_of_changed_copy(new, old[part], is_test[part])
            # Rows that follow from their neighbours are no evidence, see ``_surprise``.
            chance = max(chance, float(np.exp(-table.surprise[part][is_test[part]].sum())))
            if chance < 1:
                where = table.where[ctx.test]
                return int(np.count_nonzero((where >= start) & (where < start + n))), chance
    return 0, 1.0


def _without_lost_values(ev, old, new) -> np.ndarray:
    """``old`` with a gap for every value that its column lost in the fit input ``new``.

    Lost are gaps if none is left, and values so frequent that a sample of the
    rows would hold them: the rows were filled, clipped, rounded or recoded.
    """
    if ev.values is None:
        ev.values = [np.unique(column[~np.isnan(column)], return_counts=True) for column in old.T]
    out = old.copy()
    for column, now, (values, counts) in zip(out.T, new.T, ev.values):
        gaps = np.isnan(column)
        frequent = values[np.exp(-counts * (len(new) / len(old))) < RULED_OUT]
        if len(frequent):
            column[np.isin(column, frequent[~np.isin(frequent, now)])] = np.nan
        if gaps.any() and np.isnan(now).any():
            column[gaps] = np.inf  # still there: a gap equals a gap
    return out


def rows_like_changed_ones(ctx, X, names) -> tuple[np.ndarray, np.ndarray]:
    """Which of these test rows a training row could equal after the change that ``X`` shows,
    and which of them that change would have removed."""
    nothing = np.zeros(len(names), dtype=bool)
    old, new = evaluated_cells(ctx.ev), _cells(X)
    if old is None or new is None or new.shape[1] != old.shape[1] or len(new) == 0:
        return nothing, nothing
    cells = _without_lost_values(ctx.ev, old, new)
    _, first = np.unique(ctx.ev.fps, return_index=True)
    rows = cells[first[np.searchsorted(ctx.uniq, names)]]
    removed = np.isnan(rows).any(axis=1)
    train = cells[ctx.train]
    train = train[np.isnan(train).any(axis=1)]
    like = nothing.copy()
    if len(train):
        step = max(1, 20_000_000 // train.size)
        for lo in range(0, len(rows), step):
            block = rows[lo : lo + step, None, :]
            like[lo : lo + step] = ((block == train) | np.isnan(train)).all(axis=2).any(axis=1)
    return like, removed


# --------------------------------------------------------------------------- rows in order


_POWERS: dict = {}


def _powers(n: int):
    """The first ``n`` powers of an odd number and of its inverse, modulo 2**64."""
    if len(_POWERS.get("up", ())) < n:
        base = 0x9E3779B97F4A7C15
        with np.errstate(over="ignore"):
            for name, factor in (("up", base), ("down", pow(base, -1, 2**64))):
                _POWERS[name] = np.cumprod(np.full(n, factor, dtype=np.uint64))
    return _POWERS["up"][:n], _POWERS["down"][:n]


def _windows(fps, width: int) -> np.ndarray:
    """A hash of every ``width`` consecutive rows."""
    values = fps.view(np.uint64)
    n = len(values)
    up, down = _powers(n)
    with np.errstate(over="ignore"):
        total = np.concatenate([np.zeros(1, dtype=np.uint64), np.cumsum(values * up)])
        return ((total[width:] - total[: n - width + 1]) * down[: n - width + 1]).view(np.int64)


def in_training_order(run, train_fps) -> bool:
    """Whether the training rows, in order and started over at the end, contain ``run``."""
    if len(train_fps) == 0:
        return False
    cycle = np.resize(train_fps, len(train_fps) + len(run))
    starts = np.arange(len(train_fps))
    for j in range(min(len(run), 64)):  # few starts fit more than a few rows
        starts = starts[cycle[starts + j] == run[j]]
        if len(starts) <= 2:
            return any(np.array_equal(cycle[i : i + len(run)], run) for i in starts.tolist())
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
    if width not in table.windows:
        table.windows[width] = np.unique(_windows(table.fps, width), return_index=True)
    known, first = table.windows[width]
    ours = _windows(fps, width)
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


def seen_by_origin(ctx, table: Table, X, fps) -> int | None:
    """Test rows that the fit got from an outside table, if it is known which rows of it."""
    source = table.X()
    shared = rows_by_origin(X, fps, source, table.fps) if source is not None else None
    if shared is None:
        return None
    if table.where is not None:
        return int(np.count_nonzero(shared[table.where[ctx.test]]))
    return _at_least(ctx, table, shared)


def _at_least(ctx, table: Table, copied) -> int:
    """Test rows among ``copied`` rows of a table, when it is unknown which rows were evaluated.

    Of several copies of a value, the fit is assumed to have missed the evaluated ones.
    """
    missed = table.fps[~copied]
    missed = missed[np.isin(missed, ctx.uniq)]
    missing = np.bincount(np.searchsorted(ctx.uniq, missed), minlength=len(ctx.uniq))
    return int(np.maximum(ctx.test_counts - missing, 0).sum())


def seen_in_order(ctx, table: Table, fps) -> tuple[int, float]:
    """(test rows the fit holds as a stretch of ``table``, the chance of a coincidence)."""
    test = ctx.test
    if table.where is not None:
        surprise = np.zeros(len(table.fps))
        surprise[table.where[test]] = table.surprise[table.where[test]]
        surprise[table.where[ctx.train]] = 0.0
    else:
        surprise = table.surprise * (len(test) / len(table.fps))
    copied, chance = np.zeros(len(table.fps), dtype=bool), 1.0
    for piece in _pieces(fps, ctx.train_fps):
        found, agree = _rows_in_order(piece, table, surprise, ctx.train_fps)
        if (
            table is ctx.ev.table
            and np.array_equal(piece, table.fps[test])
            and not in_training_order(piece, ctx.train_fps)
        ):
            # the test rows alone, which need not be a stretch of the evaluated data
            found = np.zeros(len(table.fps), dtype=bool)
            found[test] = True
            agree = float(np.exp(-surprise[test].sum()))
        if agree < chance:
            copied, chance = found, agree
    if table.where is not None:
        return int(copied[table.where[test]].sum()), chance
    return _at_least(ctx, table, copied), chance


def seen_by_numbers(ctx, table: Table, fps, arrays) -> tuple[int, float]:
    """(test rows that the fit holds as ``table[rows]`` for known row numbers ``rows``, chance).

    Known are arrays of row numbers or masks that existed before the fold, and those that
    shuffle and resample used inside it. Other rows may come before or after.
    """
    if table.where is None:
        return 0, 1.0
    size, source = len(table.fps), table.X()
    numbers = [rows for taken_from, rows in ctx.taken if taken_from is source]
    numbers += [a for a in arrays if getattr(a, "ndim", 0) == 1 and a.dtype.kind in "iub"]
    for rows in numbers:
        if rows.dtype == bool:
            rows = np.flatnonzero(rows) if len(rows) == size else rows[:0]
        m = len(rows)
        if not 0 < m <= len(fps) or rows.min() < 0 or rows.max() >= size:
            continue
        test = np.zeros(size, dtype=bool)
        test[table.where[ctx.test]] = True
        used = np.unique(rows)
        taken = table.fps[rows]
        if np.array_equal(fps[:m], taken) or np.array_equal(fps[-m:], taken):
            chance = float(np.exp(-table.surprise[used[test[used]]].sum()))
            return int(np.isin(table.where[ctx.test], used).sum()), chance
    return 0, 1.0


# --------------------------------------------------------------------------- outside tables


_KINDS: dict = {}  # type -> how to look for arrays in its instances


def _is_user_module(name) -> bool:
    top = (name or "").split(".")[0]
    if top in _LIBRARY_PACKAGES or top in sys.stdlib_module_names and top != "__main__":
        return False
    path = getattr(sys.modules.get(name), "__file__", None) or ""
    return "site-packages" not in path and "dist-packages" not in path


def _kind(cls) -> str:
    kind = _KINDS.get(cls)
    if kind is None:
        if issubclass(cls, np.ndarray) or issubclass(cls, (sparse.spmatrix, sparse.sparray)):
            kind = "array"
        elif issubclass(cls, dict):
            kind = "dict"
        elif issubclass(cls, (list, tuple)):
            kind = "list"
        elif issubclass(cls, type(sys)):
            kind = "module"
        elif issubclass(cls, type):
            kind = "class"
        elif cls.__module__.split(".")[0] == "pandas" and hasattr(cls, "iloc"):
            kind = "array"
        elif _is_user_module(cls.__module__) and hasattr(cls, "__dict__"):
            kind = "object"
        else:
            kind = "other"
        _KINDS[cls] = kind
    return kind


_MANY_ITEMS = 256


def _arrays_in(values) -> list:
    """Arrays, DataFrames and lists of rows among ``values`` and up to two levels inside them.

    Looked into are dicts, short lists, objects and classes of the user's own
    code, and the user's modules.
    """
    found, seen = [], set()
    level = list(values)
    for depth in range(3):
        inner: list = []
        for value in level:
            kind = _kind(type(value))
            if kind == "other" or id(value) in seen:
                continue
            seen.add(id(value))
            if kind == "array":
                found.append(value)
            elif kind == "list":
                if value and isinstance(value[0], (list, tuple)) and value[0] and np.isscalar(value[0][0]):
                    found.append(value)
                elif len(value) <= 64:
                    inner.extend(value)
            elif kind == "dict":
                if len(value) <= _MANY_ITEMS:
                    inner.extend(list(value.values()))
            elif kind == "object" or _is_user_module(
                getattr(value, "__module__" if kind == "class" else "__name__", "")
            ):
                attributes = getattr(value, "__dict__", None) or {}
                if len(attributes) <= _MANY_ITEMS:
                    inner.extend(list(attributes.values()))
                if kind == "object":
                    inner.append(type(value))
        level = inner
    return found


def outside_arrays(ctx, frame) -> list:
    """Arrays that existed before the fold: among globals, captured and callers' variables."""
    from sklearn.base import BaseEstimator

    from ._hooks import _run_in_fold

    inside = []
    while frame is not None and frame.f_code is not _run_in_fold.__code__:
        if not _is_library(frame):
            inside.append(frame)
        frame = frame.f_back
    key = tuple(f.f_code for f in inside)
    if key in ctx.arrays:
        return ctx.arrays[key]
    values: list = []
    modules = {}
    for f in inside:
        modules[id(f.f_globals)] = f.f_globals
        names = f.f_locals
        values += [names[name] for name in f.f_code.co_freevars if name in names]
        arguments = f.f_code.co_varnames[:1]
        owner = names.get(arguments[0]) if arguments else None
        if isinstance(owner, BaseEstimator):
            # Parameters were there before the fold; other attributes may be set by fit.
            values += [getattr(owner, name, None) for name in owner._get_param_names()]
            values.append(type(owner))
    while frame is not None:
        if not _is_library(frame):
            modules[id(frame.f_globals)] = frame.f_globals
            values += list(frame.f_locals.values())
        frame = frame.f_back
    for names in modules.values():
        values += list(names.values())
    # An array the evaluated rows were taken from counts even if no variable holds it.
    sources = [X for X, _ in _origins(ctx.ev.X, len(ctx.ev.fps))[1:] if not isinstance(X, tuple)]
    ctx.arrays[key] = _arrays_in(sources + values)
    return ctx.arrays[key]


def _same_columns(ctx, X) -> bool:
    mine, theirs = _shape(ctx.ev.X), _shape(X)
    return len(mine) == len(theirs) and mine[1:] == theirs[1:] and X is not ctx.ev.X


def _columns(X, columns):
    return X.iloc[:, columns] if hasattr(X, "iloc") else X[:, columns]


def _is_table_with(ev, X, other_columns: bool) -> bool:
    """Whether ``X`` is a table that can hold the evaluated columns, alone or with other columns."""
    mine, theirs = _shape(ev.X), _shape(X)
    if not len(mine) == len(theirs) == 2 or any(isinstance(a, list) or sparse.issparse(a) for a in (ev.X, X)):
        return False
    return theirs[1] > mine[1] if other_columns else theirs[1] >= mine[1]


def _parts(ev, X, arrays) -> list:
    """``X`` without its other columns, such as an identifier or the target.

    Which columns were evaluated is known from a table with the same columns
    that holds the evaluated rows, such as ``train`` for
    ``train[features].to_numpy()``. Otherwise the target may be the last or the
    first column.
    """
    n_columns, width = _shape(ev.X)[1], _shape(X)[1]
    parts = [_columns(X, columns) for twin, columns in _twins(ev, arrays) if _shape(twin)[1] == width]
    if width == n_columns + 1:
        parts += [_columns(X, slice(None, -1)), _columns(X, slice(1, None))]
    return parts


def _reference(X):
    try:
        return weakref.ref(X)
    except TypeError:
        return lambda: X  # a list


def outside_tables(ctx, arrays):
    """The arrays that the evaluated rows were taken from, also those with more columns."""
    ev = ctx.ev
    n, *columns = _shape(ev.X)
    for X in arrays:
        size, *others = _shape(X)
        wider = _is_table_with(ev, X, other_columns=True)
        if X is ev.X or size < n or not (others == columns or wider):
            continue
        hit = ev.tables.get(id(X))
        if hit is None or hit[0]() is not X:
            ref = _reference(X)
            tables = [_table(ev, part, X, ref, arrays) for part in (_parts(ev, X, arrays) if wider else [X])]
            hit = ev.tables[id(X)] = (ref, next((t for t in tables if t is not None), None))
        if hit[1] is not None:
            yield hit[1]


def _table(ev, part, X, ref, arrays) -> Table | None:
    """``X``, or the columns ``part`` of it, as a table if the evaluated rows were taken from it."""
    fps = fp.fingerprints(part, use_cache=False)
    if fps is None:
        return None
    where, known = _evaluated_rows_in(ev, X, fps, arrays), True
    if where is None:
        at, chance = _in_order(ev.fps, fps)
        if chance < RULED_OUT:  # which of several equal rows was evaluated is a guess
            where, known = at, False
    if where is None and not (
        _contains(ev.fps, fps) or _contains_labelled(ev, fps, arrays) or _split_in_two(ev, fps, arrays)
    ):
        return None
    table = _table_of(ref, fps, where)
    table.exact = where is not None and known
    return table


def _evaluated_rows_in(ev, X, fps, arrays) -> np.ndarray | None:
    """The row of ``X`` that each evaluated row was taken from, if that is known.

    Known from a shared memory block, from train_test_split and the like, from
    the labels of a DataFrame, or from the array of row numbers or the mask
    used to select the rows.
    """
    n = len(ev.fps)
    where = None
    others = _origins(X, len(fps))
    origins = _origins(ev.X, n)
    for twin, _ in _twins(ev, arrays):
        origins += _origins(twin, n)[1:]
    for source, ours in origins:
        for target, theirs in others:
            if _same_array(source, target):
                order = np.argsort(theirs, kind="stable")
                where = order[np.minimum(np.searchsorted(theirs, ours, sorter=order), len(fps) - 1)]
                break
        if where is not None:
            break
    if where is None and hasattr(X, "iloc") and hasattr(ev.X, "iloc") and X.index.is_unique:
        where = X.index.get_indexer(ev.X.index)
    if where is None or np.any(where < 0) or not np.array_equal(fps[where], ev.fps):
        where = _rows_of_twin(ev, X, fps, arrays)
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


def _twins(ev, arrays) -> list:
    """(table, columns) for the tables that hold the evaluated rows one by one, such as ``train``
    for ``train[features].to_numpy()``."""
    if ev.twins is None:
        ev.twins = []
        n = len(ev.fps)
        for X in arrays:
            if X is ev.X or not _is_table_with(ev, X, other_columns=False) or _shape(X)[0] != n:
                continue
            columns = _evaluated_columns(ev.X, X)
            if columns is not None:
                ev.twins.append((X, columns))
    return ev.twins


def _evaluated_columns(ours, theirs) -> list | None:
    """The column of ``theirs`` that equals each column of ``ours``, or None."""
    names = list(range(_shape(theirs)[1]))
    found = []
    for i in range(_shape(ours)[1]):
        column = _columns(ours, [i])
        head = fp.fingerprints(column[:64], use_cache=False)
        fps = None
        for j in names:
            other = _columns(theirs, [j])
            if not np.array_equal(fp.fingerprints(other[:64], use_cache=False), head):
                continue
            fps = fp.fingerprints(column, use_cache=False) if fps is None else fps
            if np.array_equal(fp.fingerprints(other, use_cache=False), fps):
                found.append(j)
                names.remove(j)
                break
        else:
            return None
    return found


def _rows_of_twin(ev, X, fps, arrays) -> np.ndarray | None:
    """The row of ``X`` that each evaluated row was taken from, by the labels or all columns of a twin."""
    for twin, _ in _twins(ev, arrays):
        if _shape(twin)[1:] != _shape(X)[1:]:
            continue
        if hasattr(X, "iloc") and hasattr(twin, "iloc") and X.index.is_unique:
            at = X.index.get_indexer(twin.index)
            if np.all(at >= 0) and np.array_equal(fps[at], ev.fps):
                return at
        theirs, ours = fp.fingerprints(X, use_cache=False), fp.fingerprints(twin, use_cache=False)
        if theirs is None or ours is None:
            continue
        known, first = np.unique(theirs, return_index=True)
        at = np.minimum(np.searchsorted(known, ours), len(known) - 1)
        if len(known) == len(theirs) and np.array_equal(known[at], ours):
            return first[at]
    return None


def _contains(ours, theirs) -> bool:
    """Whether ``ours`` were taken from ``theirs``, rather than equal to some of them.

    ``theirs`` must hold every row at least as often, and for an unrelated
    table this must be unlikely: to hold them at all, or in the same order.
    """
    covered, chance = _covered(ours, theirs)
    return covered and (chance < RULED_OUT or _in_order(ours, theirs)[1] < RULED_OUT)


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
        if _shape(other) not in ((len(fps),), (len(fps), 1)):
            continue
        labels = fp.fingerprints(other, use_cache=False)
        if labels is not None and _contains(ours, _windows(np.column_stack([fps, labels]).ravel(), 2)[::2]):
            return True
    return False


def _split_in_two(ev, fps, arrays) -> bool:
    """Whether the table is the evaluated rows and a second array, such as a hold-out set."""
    for rest in arrays:
        if _shape(rest) != (len(fps) - len(ev.fps), *_shape(ev.X)[1:]):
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


def _in_order(ours, theirs) -> tuple[np.ndarray | None, float]:
    """Row numbers at which ``theirs`` has ``ours`` in order, with gaps, and the chance of that.

    Waiting for the next row of ``ours`` among unrelated rows takes a geometric number of
    rows, so the chance is a Chernoff bound on a sum of geometric waiting times.
    """
    wanted = ours.tolist()
    found: list = []
    for i, value in enumerate(theirs.tolist()):
        if value == wanted[len(found)]:
            found.append(i)
            if len(found) == len(wanted):
                break
    if len(found) < len(wanted):
        return None, 1.0
    chance = np.exp(-_surprise(ours))
    z = np.linspace(0.01, 0.99, 99)[:, None]
    bound = np.log(chance * z / (1 - (1 - chance) * z)).sum(axis=1) - len(theirs) * np.log(z[:, 0])
    return np.array(found), float(np.exp(min(0.0, bound.min())))


def other_data(ctx, arrays, X, fps) -> tuple[bool, np.ndarray | None]:
    """Whether the fit got data from outside the fold that is not known to hold the evaluated rows.

    Also the fingerprints of that array if the fit got all of it, alone or
    next to the training rows.
    """
    pieces = list(_pieces(fps, ctx.train_fps))
    lengths = {len(piece) for piece in pieces}
    sources = [source for source, _ in _origins(X, len(fps))]
    tables = [table.fps for _, table in ctx.ev.tables.values() if table is not None]
    part = False
    for other in arrays:
        known = ctx.ev.tables.get(id(other))
        if not _same_columns(ctx, other) or known is not None and known[1] is not None:
            continue
        if _shape(other)[0] in lengths:
            got = fp.fingerprints(other, use_cache=False)
            if got is not None and any(np.array_equal(got, rows) for rows in [ctx.ev.fps, *tables]):
                continue  # a copy of the evaluated data or of what it was taken from
            if got is not None and any(np.array_equal(piece, got) for piece in pieces):
                return True, got
        part = part or any(source is other for source in sources)
    return part, None


def without_other_data(ctx, arrays, fps) -> np.ndarray | None:
    """The fit input without an array of other data that was put before or after the rest."""
    n = len(fps)
    for other in arrays:
        known = ctx.ev.tables.get(id(other))
        m = _shape(other)[0]
        if not _same_columns(ctx, other) or known is not None and known[1] is not None or not 0 < m < n:
            continue
        got = fp.fingerprints(other, use_cache=False)
        if got is not None and np.array_equal(fps[-m:], got):
            return fps[:-m]
        if got is not None and np.array_equal(fps[:m], got):
            return fps[m:]
    return None


def before_shuffling(X):
    """The array that ``X`` is a shuffled copy of, as made by scikit-learn's shuffle, or None."""
    step = STORE.taken_from(X)
    if step is None:
        return None
    source, rows = step
    n = _shape(source)[0]
    return source if len(rows) == n == len(np.unique(rows)) else None


def is_unrelated(ctx, X, other) -> bool:
    """Whether the test rows a fit got are rows of other data that happen to be equal.

    So it is when the fit got an array (``other``) that shares no more rows
    with the evaluated data than unrelated rows would, or a DataFrame without
    any label of the evaluated rows.
    """
    if other is not None:
        return not _related(ctx, other)
    rows = rows_by_label(ctx, X)
    return rows is not None and not (rows >= 0).any()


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
