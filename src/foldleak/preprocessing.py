"""Two spectral preprocessing transformers, for chemometrics workflows.

``MSC`` learns a reference spectrum (the mean of the rows it is fitted on), so
fitting it on all samples before cross-validation leaks the test rows into the
training rows. ``SNV`` works on each row by itself and learns nothing, so it is
safe to apply before splitting.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class SNV(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Standard normal variate: centre each row and divide by its sample standard deviation."""

    def fit(self, X, y=None):
        validate_data(self, X, reset=True)
        return self

    def transform(self, X):
        X = validate_data(self, X, reset=False)
        mean = X.mean(axis=1, keepdims=True)
        std = X.std(axis=1, ddof=1, keepdims=True)
        return (X - mean) / std


class MSC(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Multiplicative scatter correction against the mean spectrum of the fitted rows.

    Each row ``x`` is regressed on the reference ``r`` (``x = a + b * r``) and
    replaced by ``(x - a) / b``.
    """

    def fit(self, X, y=None):
        X = validate_data(self, X, reset=True)
        self.reference_ = X.mean(axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self, "reference_")
        X = validate_data(self, X, reset=False)
        r = self.reference_
        rc = r - r.mean()
        slope = ((X - X.mean(axis=1, keepdims=True)) @ rc) / (rc @ rc)
        intercept = X.mean(axis=1) - slope * r.mean()
        return (X - intercept[:, None]) / slope[:, None]
