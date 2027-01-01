"""Measure foldleak's run-time overhead.

Each measurement runs in a fresh Python process, plain and instrumented runs
alternate, and the median of the repeats is reported. The workload is a grid
search over a three-step pipeline (20 candidates x 5 folds) plus one
cross_val_score on data scaled and projected before cross-validation (a leak
that foldleak reports). A second workload is the slowest case for the checks inside a
fold: a BaggingRegressor of 20 small pipelines on features with 3 or 1,000,000 levels.

    python benchmarks/overhead.py [--repeats 5]
"""

from __future__ import annotations

import argparse
import platform
import statistics
import subprocess
import sys

CHILD = r"""
import sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

n, p, mode = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng(0)
X = rng.normal(size=(n, p))
y = X[:, :5].sum(1) + rng.normal(size=n)
if mode == "instrumented":
    import foldleak
    foldleak.enable(action="record")
start = time.perf_counter()
grid = {"pca__n_components": [5, 10, 20, 30], "ridge__alpha": [0.01, 0.1, 1, 10, 100]}
GridSearchCV(make_pipeline(StandardScaler(), PCA(), Ridge()), grid, cv=5).fit(X, y)
Xp = PCA(10).fit_transform(StandardScaler().fit_transform(X))
cross_val_score(Ridge(), Xp, y, cv=5)
print(time.perf_counter() - start)
"""

BAGGING = r"""
import sys, time
import numpy as np
from sklearn.ensemble import BaggingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

n, p, mode, levels = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
rng = np.random.default_rng(0)
X = rng.integers(0, levels, size=(n, p)).astype(float)
y = rng.normal(size=n)
model = BaggingRegressor(make_pipeline(StandardScaler(), Ridge()), 20, random_state=0)
cross_val_score(model, X, y, cv=5)
if mode == "instrumented":
    import foldleak
    foldleak.enable(action="record")
start = time.perf_counter()
for _ in range(3):
    cross_val_score(model, X, y, cv=5)
print(time.perf_counter() - start)
"""

SIZES = [(500, 50), (5000, 200), (50000, 100)]
BAGGING_SIZES = [(300, 3, 3), (3000, 3, 3), (20000, 5, 3), (300, 3, 10**6), (20000, 5, 10**6)]


def run(n: int, p: int, mode: str, levels: int | None = None) -> float:
    child = [CHILD, str(n), str(p), mode] if levels is None else [BAGGING, str(n), str(p), mode, str(levels)]
    out = subprocess.run(
        [sys.executable, "-c", *child],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(out.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    import numpy
    import sklearn

    import foldleak

    print(
        f"Python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
        f"NumPy {numpy.__version__}, foldleak {foldleak.__version__}, "
        f"{platform.system()} {platform.machine()}"
    )
    print(f"{'rows x cols':>14}  {'plain (s)':>9}  {'instrumented (s)':>16}  {'ratio':>5}")
    for n, p, levels in [(*size, None) for size in SIZES] + BAGGING_SIZES:
        plain, inst = [], []
        for _ in range(args.repeats):
            plain.append(run(n, p, "plain", levels))
            inst.append(run(n, p, "instrumented", levels))
        a, b = statistics.median(plain), statistics.median(inst)
        what = "" if levels is None else f"  bagging, {levels:,} levels"
        print(f"{f'{n} x {p}':>14}  {a:9.2f}  {b:16.2f}  {b / a:5.2f}{what}")


if __name__ == "__main__":
    main()
