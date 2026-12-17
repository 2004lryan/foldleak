"""Catch data leakage in scikit-learn cross-validation at run time."""

from ._api import clear, disable, enable, is_enabled, report
from ._findings import Finding, FoldOverlap, LeakageError, LeakageWarning

__version__ = "0.1.0"
__all__ = [
    "Finding",
    "FoldOverlap",
    "LeakageError",
    "LeakageWarning",
    "clear",
    "disable",
    "enable",
    "is_enabled",
    "report",
    "__version__",
]
