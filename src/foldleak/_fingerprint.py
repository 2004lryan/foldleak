"""Row fingerprints: one integer per row, equal for rows with equal values.

A row's fingerprint is the hash of its bytes after conversion to a contiguous
float64 array, so the same values give the same fingerprint whether they come
from a float32 or float64 NumPy array, a pandas DataFrame or a list. Negative
zero is folded into zero and every NaN into one NaN. Non-numeric tables
(strings, categories) are hashed with pandas, sparse matrices by their
non-zero entries (giving the same fingerprint as the dense row), and 1-D
sequences of strings element by element.

Fingerprints are only compared within one Python process. Numeric rows are
hashed with a vectorised 64-bit multiply-and-sum hash (see ``_hash_rows``);
other rows with Python's built-in ``hash``.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np

_CACHE: "OrderedDict[int, tuple[Any, tuple, np.ndarray]]" = OrderedDict()
_CACHE_SIZE = 8


def clear_cache() -> None:
    _CACHE.clear()


def _signature(X: Any) -> tuple:
    if isinstance(X, np.ndarray):
        return ("nd", X.shape, X.dtype.str, X.__array_interface__["data"][0], X.strides)
    shape = getattr(X, "shape", None)
    if shape is not None:
        return (type(X).__name__, tuple(shape), getattr(X, "nnz", None))
    try:
        return (type(X).__name__, None, len(X))
    except TypeError:
        return (type(X).__name__, None, None)


def take_rows(X: Any, idx: np.ndarray) -> Any:
    """Rows ``idx`` of a DataFrame, sparse matrix, array or list."""
    if hasattr(X, "iloc"):
        return X.iloc[idx]
    if hasattr(X, "tocsr") and hasattr(X, "nnz"):
        return X.tocsr()[idx]
    if isinstance(X, (list, tuple)):
        return [X[i] for i in idx]
    return np.asarray(X)[idx]


def n_rows(X: Any) -> int | None:
    shape = getattr(X, "shape", None)
    if shape is not None and len(shape) >= 1:
        return int(shape[0])
    try:
        return len(X)
    except TypeError:
        return None


def n_columns(X: Any) -> int | None:
    shape = getattr(X, "shape", None)
    if shape is not None:
        return int(shape[1]) if len(shape) >= 2 else 1
    return None


_MULTIPLIERS = np.empty(0, dtype=np.uint64)
_MIX1 = np.uint64(0xFF51AFD7ED558CCD)
_MIX2 = np.uint64(0xC4CEB9FE1A85EC53)


def _multipliers(width: int) -> np.ndarray:
    global _MULTIPLIERS
    if _MULTIPLIERS.shape[0] < width:
        rng = np.random.default_rng(0x5EED)
        new = rng.integers(0, 2**63, size=max(width, 64), dtype=np.uint64) * np.uint64(2)
        _MULTIPLIERS = new + np.uint64(1)  # odd multipliers
    return _MULTIPLIERS[:width]


def _spread(bits: np.ndarray) -> np.ndarray:
    """Mix each value's bits; a one-to-one map that keeps 0 at 0.

    Small integers differ only in the top bits of their float64 patterns, and a
    product modulo 2**64 never carries high bits downwards, so without this step
    rows of integers would share a few thousand sums.
    """
    with np.errstate(over="ignore"):
        out = bits >> np.uint64(32)
        out ^= bits
        out *= _MIX1
        out ^= out >> np.uint64(29)
    return out


def _hash_rows(arr: np.ndarray) -> np.ndarray:
    """Vectorised 64-bit hash of each row's float64 bit patterns.

    Each value's bits are spread over the whole word, multiplied by the
    column's own random odd constant and the products summed modulo 2**64, then
    mixed. Two rows that differ in any column get different sums unless the
    differences cancel out, which for real data happens with probability about
    2**-64.
    """
    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64)
    bits = np.ascontiguousarray(arr.reshape(n, -1)).view(np.uint64)
    width = bits.shape[1]
    mult = _multipliers(width)
    out = np.full(n, np.uint64(width), dtype=np.uint64)
    step = max(1, 4_000_000 // max(width, 1))
    with np.errstate(over="ignore"):
        for lo in range(0, n, step):
            block = _spread(bits[lo : lo + step])
            block *= mult
            out[lo : lo + step] += block.sum(axis=1, dtype=np.uint64)
    return _mix(out)


def _mix(out: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        out ^= out >> np.uint64(33)
        out *= _MIX1
        out ^= out >> np.uint64(33)
        out *= _MIX2
        out ^= out >> np.uint64(33)
    return out.view(np.int64)


def _hash_sparse(X) -> np.ndarray:
    """Same hash as ``_hash_rows`` on the dense rows, computed from the non-zero entries only.

    Zeros stay 0 when spread and contribute nothing to the sum, so summing over
    the stored entries gives exactly the dense row's sum.
    """
    csr = X.tocsr(copy=True)
    csr.sum_duplicates()
    n, width = csr.shape
    data = _spread(_numeric(np.asarray(csr.data)).view(np.uint64))
    mult = _multipliers(max(width, 1))
    indptr = np.asarray(csr.indptr, dtype=np.intp)
    with np.errstate(over="ignore"):
        products = data * mult[np.asarray(csr.indices, dtype=np.intp)]
        csum = np.concatenate([np.zeros(1, dtype=np.uint64), np.cumsum(products, dtype=np.uint64)])
        out = csum[indptr[1:]] - csum[indptr[:-1]] + np.uint64(width)
    return _mix(out.astype(np.uint64, copy=False))


def _numeric(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, dtype=np.float64, copy=True, order="C")
    out += 0.0  # -0.0 becomes 0.0
    nan = np.isnan(out)
    if nan.any():
        out[nan] = np.nan
    return out


def _hash_objects(values) -> np.ndarray:
    return np.fromiter((hash(repr(v)) for v in values), dtype=np.int64)


def _compute(X: Any) -> np.ndarray | None:
    # pandas objects
    if hasattr(X, "iloc") and hasattr(X, "to_numpy"):
        try:
            values = X.to_numpy(dtype=np.float64)
        except (TypeError, ValueError):
            import pandas as pd

            frame = X if X.ndim == 2 else X.to_frame()
            hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy()
            return hashed.astype(np.int64, copy=False)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        return _hash_rows(_numeric(values))

    # scipy sparse matrices and arrays
    if hasattr(X, "tocsr") and hasattr(X, "nnz"):
        return _hash_sparse(X)

    if isinstance(X, (str, bytes, dict)):
        return None
    try:
        arr = np.asarray(X)
    except Exception:
        return None
    if arr.ndim == 0:
        return None
    if arr.dtype.kind in "biufc":
        if arr.dtype.kind == "c":
            arr = np.stack([arr.real, arr.imag], axis=-1)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return _hash_rows(_numeric(arr))
    try:
        numeric = arr.astype(np.float64)
    except (TypeError, ValueError):
        if arr.ndim == 1:
            return _hash_objects(arr.tolist())
        return _hash_objects(tuple(row) for row in arr.reshape(arr.shape[0], -1).tolist())
    if numeric.ndim == 1:
        numeric = numeric.reshape(-1, 1)
    return _hash_rows(_numeric(numeric))


def fingerprints(X: Any, use_cache: bool = True) -> np.ndarray | None:
    """Return an int64 array with one fingerprint per row of ``X``, or None."""
    if X is None:
        return None
    key = id(X)
    sig = _signature(X)
    if use_cache:
        hit = _CACHE.get(key)
        if hit is not None and hit[0] is X and hit[1] == sig:
            _CACHE.move_to_end(key)
            return hit[2]
    try:
        fps = _compute(X)
    except Exception as exc:
        from ._errors import internal_error

        internal_error(f"fingerprinting a {type(X).__name__}", exc)
        return None
    if fps is None:
        return None
    if use_cache:
        _CACHE[key] = (X, sig, fps)
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    return fps
