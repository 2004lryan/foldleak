"""Structured findings, the warning category and the exception."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field


class LeakageWarning(UserWarning):
    """Emitted when a cross-validation split is contaminated by a fit that saw its test rows."""


class LeakageError(Exception):
    """Raised instead of a warning when foldleak is enabled with ``action="raise"``."""

    def __init__(self, findings):
        self.findings = list(findings)
        super().__init__("\n\n".join(str(f) for f in self.findings))


@dataclass
class FoldOverlap:
    """How many rows of one test fold a fit saw (1-based fold number)."""

    fold: int
    rows_seen: int
    test_rows: int


@dataclass
class Finding:
    """One fitted object whose fit saw rows that were later used as test rows.

    Attributes:
        estimator: class name of the fitted object, e.g. ``"StandardScaler"``.
        fitted_at: user code line of the fit, ``"file.py:12"``.
        fit_method: ``"fit"``, ``"fit_transform"`` or ``"fit_resample"``.
        kind: ``"fitted-before-evaluation"``, ``"resampled-before-evaluation"``
            or ``"fitted-during-evaluation"``.
        evaluation: the evaluation call, e.g. ``"cross_val_score"`` or ``"GridSearchCV.fit"``.
        evaluated_at: user code line of the evaluation call.
        supervised: True when the fit used the target ``y`` (or, for resamplers, always).
        severity: ``"high"`` for supervised leaks, ``"medium"`` otherwise.
        folds: the affected folds with the number of test rows the fit saw.
        n_folds: number of splits in the evaluation.
        message: one-paragraph description.
        fix: suggested rewrite as Python code.
    """

    estimator: str
    fitted_at: str
    fit_method: str
    kind: str
    evaluation: str
    evaluated_at: str
    supervised: bool
    severity: str
    folds: list[FoldOverlap] = field(default_factory=list)
    n_folds: int = 0
    message: str = ""
    fix: str = ""
    fitted_at_path: str = ""
    evaluated_at_path: str = ""

    def __str__(self) -> str:
        text = f"[{self.severity}] {self.message}"
        if self.fix:
            text += "\n  Suggested fix:\n" + textwrap.indent(self.fix, "    ")
        return text
