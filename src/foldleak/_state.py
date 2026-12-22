"""Process-wide store of fit records, lineage edges and findings."""

from __future__ import annotations

import itertools
import threading
import weakref
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._callsite import CallSite

# Ancestor marker for rows a resampler created rather than copied.
SYNTHETIC = "synthetic"

# Attributes that a fit sets without learning anything from the rows.
SHAPE_ONLY_ATTRIBUTES = frozenset(
    {
        "n_features_in_",
        "feature_names_in_",
        "n_samples_seen_",
        "_sklearn_output_config",
        "_sklearn_auto_wrap_output_keys",
        "_metadata_request",
    }
)


@dataclass(eq=False)
class FitRecord:
    id: int
    seq: int
    cls_name: str
    est_repr: str
    method: str
    site: CallSite
    fps: np.ndarray
    counter: Counter
    y_passed: bool
    stateless: bool
    is_sampler: bool = False
    template: Any = None  # unfitted clone, for re-fitting during verification
    X: Any = None
    y: Any = None
    n_created: int = 0
    sources: Counter | None = None  # resamplers: input rows of the classes that were grown
    cache: dict = field(default_factory=dict)  # results of the re-fit checks


@dataclass
class FoldContext:
    X: Any
    uniq: np.ndarray  # sorted distinct fingerprints of the evaluated rows
    train_counts: np.ndarray  # copies of each distinct value among the training rows
    test_counts: np.ndarray
    all_counts: np.ndarray  # copies among all evaluated rows, in the split or not
    train_fps: np.ndarray  # fingerprints of the training rows, in split order
    n_features: int | None
    fold: int | None
    n_folds: int
    evaluation: str
    evaluated_at: CallSite
    # Fingerprints of rows that transformers and resamplers made while this split was trained.
    made: list = field(default_factory=list)


@dataclass
class EvalContext:
    X: Any
    fps: np.ndarray
    splits: list
    evaluation: str
    evaluated_at: CallSite
    uniq: np.ndarray | None = None
    inverse: np.ndarray | None = None
    folds: dict = field(default_factory=dict)  # (len(train), test bytes) -> FoldContext


@dataclass
class Store:
    lock: threading.RLock = field(default_factory=threading.RLock)
    enabled: bool = False
    action: str = "warn"
    verify: bool = True
    records: dict = field(default_factory=dict)
    obj_records: dict = field(default_factory=dict)  # id(obj) -> (weakref or obj, record id)
    edges: dict = field(default_factory=dict)  # output fingerprint -> {(record id or None, input fp)}
    findings: list = field(default_factory=list)
    finding_index: dict = field(default_factory=dict)
    evaluations: "OrderedDict[int, EvalContext]" = field(default_factory=OrderedDict)
    # id(output object) -> (weak reference, {fingerprint: record ids}) for rows that passed
    # through those fitted objects unchanged; valid only while that very object is alive.
    passthrough: dict = field(default_factory=dict)
    counter: Any = field(default_factory=lambda: itertools.count(1))

    def clear(self) -> None:
        with self.lock:
            self.records.clear()
            self.obj_records.clear()
            self.edges.clear()
            self.findings.clear()
            self.finding_index.clear()
            self.evaluations.clear()
            self.passthrough.clear()

    def next_id(self) -> int:
        return next(self.counter)

    def set_record_for(self, obj, rec: FitRecord) -> None:
        try:
            ref = weakref.ref(obj)
        except TypeError:
            ref = obj
        self.obj_records[id(obj)] = (ref, rec.id)

    def record_for(self, obj) -> FitRecord | None:
        entry = self.obj_records.get(id(obj))
        if entry is None:
            return None
        ref, rec_id = entry
        target = ref() if isinstance(ref, weakref.ref) else ref
        if target is not obj:
            return None
        return self.records.get(rec_id)

    def set_passthrough(self, obj, mapping: dict) -> None:
        if not mapping:
            return
        try:
            ref = weakref.ref(obj)
        except TypeError:
            return
        key = id(obj)
        with self.lock:
            self.passthrough[key] = (ref, mapping)
        weakref.finalize(obj, self._drop_passthrough, key, ref)

    def _drop_passthrough(self, key, ref) -> None:
        with self.lock:
            entry = self.passthrough.get(key)
            if entry is not None and entry[0] is ref:
                del self.passthrough[key]

    def passthrough_for(self, obj) -> dict:
        entry = self.passthrough.get(id(obj))
        if entry is None or entry[0]() is not obj:
            return {}
        return entry[1]

    def remember_evaluation(self, ctx: EvalContext) -> None:
        with self.lock:
            self.evaluations[id(ctx.X)] = ctx
            self.evaluations.move_to_end(id(ctx.X))
            while len(self.evaluations) > 4:
                self.evaluations.popitem(last=False)

    def evaluation_for(self, X) -> EvalContext | None:
        ctx = self.evaluations.get(id(X))
        if ctx is not None and ctx.X is X:
            return ctx
        return None


STORE = Store()


class _Local(threading.local):
    def __init__(self):
        self.depth = 0
        self.suspended = False
        self.folds: list[FoldContext] = []


LOCAL = _Local()
