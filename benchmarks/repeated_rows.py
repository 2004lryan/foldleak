"""How often fits inside a fold are reported on data with few different rows.

Each model fits a scaler inside its own fit() on the rows named in the table.
Every cell counts the evaluations with a `fitted-during-evaluation` finding
among 20 simulated data sets with 60, 300 and 1,000 rows. Values are drawn
evenly, the evaluation is a 5-fold cross_val_score unless the table says
otherwise. SelectKBest before cross-validation is counted as well.

    python benchmarks/repeated_rows.py [--seeds 20] [--only leaky|correct|selection]
        [--rows 60 300 1000] [--data 3x5 ...]     (columns x levels)
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, LeaveOneOut, ShuffleSplit, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import foldleak

ROWS = (60, 300, 1000)
DATA = {
    "1 yes/no": (1, 2),
    "1 x 3 levels": (1, 3),
    "2 x 3 levels": (2, 3),
    "3 x 3 levels": (3, 3),
    "6 yes/no": (6, 2),
    "2 x 5 levels": (2, 5),
    "3 x 10 levels": (3, 10),
}


class Model(BaseEstimator):
    """Fits a scaler on ``rows(training rows)``; correct only if that uses nothing else."""

    def __init__(self, rows=None):
        self.rows = rows

    def fit(self, X, y):
        StandardScaler().fit(self.rows(X))
        return self

    def predict(self, X):
        return np.zeros(len(X))


def fill(A, values):
    return np.where(np.isnan(A), values(A), A)


def evaluate(rows, X, y, cv=5, first=None):
    model = Model(rows) if first is None else make_pipeline(first, Model(rows))
    cross_val_score(model, X, y, cv=cv, scoring=lambda *_: 0.0, error_score="raise")


def small_test_set(seed):
    return ShuffleSplit(1, test_size=0.1, random_state=seed)


def bootstrap_splits(n, rng):
    for _ in range(5):
        train = rng.integers(0, n, n)
        yield train, np.setdiff1d(np.arange(n), train)


# Each takes (X, y, rng, seed); y holds two classes.
def shuffled(X, y, rng, seed):
    evaluate(lambda A: X[rng.permutation(len(X))], X, y)


def sorted_rows(X, y, rng, seed):
    evaluate(lambda A: X[np.lexsort(X.T)], X, y)


def shuffled_small_test_set(X, y, rng, seed):
    evaluate(lambda A: X[rng.permutation(len(X))], X, y, small_test_set(seed))


def shuffled_two_folds(X, y, rng, seed):
    evaluate(lambda A: X[rng.permutation(len(X))], X, y, 2)


def other_and_small_test_set(X, y, rng, seed):
    other = draw_like(X, rng)
    evaluate(lambda A: np.r_[X, other], X, y, small_test_set(seed))


def shuffled_known_order_small_test_set(X, y, rng, seed):
    order = rng.permutation(len(X))
    evaluate(lambda A: X[order], X, y, small_test_set(seed))


def shuffled_leave_one_out(X, y, rng, seed):
    X, y = X[:300], y[:300]
    evaluate(lambda A: X[rng.permutation(len(X))], X, y, LeaveOneOut())


def shuffled_bootstrap_splits(X, y, rng, seed):
    splits = list(bootstrap_splits(len(X), rng))
    evaluate(lambda A: X[rng.permutation(len(X))], X, y, splits)


def shuffled_after_imputer(X, y, rng, seed):
    gaps = np.where(rng.random(X.shape) < 0.05, np.nan, X)
    evaluate(lambda A: gaps[rng.permutation(len(X))], gaps, y, first=SimpleImputer(keep_empty_features=True))


def shuffled_and_other(X, y, rng, seed):
    other = X[rng.integers(0, len(X), len(X) // 2)]
    evaluate(lambda A: np.r_[X[rng.permutation(len(X))], other], X, y)


def two_shuffled(X, y, rng, seed):
    evaluate(lambda A: np.r_[X, X][rng.permutation(2 * len(X))], X, y)


def copy_small_test_set(X, y, rng, seed):
    evaluate(lambda A: X.copy(), X, y, small_test_set(seed))


def train_and_test(X, y, rng, seed):
    splits = list(small_test_set(seed).split(X))
    evaluate(lambda A: np.r_[A, X[splits[0][1]]], X, y, splits)


def random_half(X, y, rng, seed):
    evaluate(lambda A: X[rng.random(len(X)) < 0.5], X, y)


def random_90(X, y, rng, seed):
    evaluate(lambda A: X[rng.permutation(len(X))[: int(0.9 * len(X))]], X, y)


def bootstrap_of_all(X, y, rng, seed):
    evaluate(lambda A: X[rng.integers(0, len(X), len(X))], X, y)


def every_second(X, y, rng, seed):
    evaluate(lambda A: X[::2].copy(), X, y)


def one_class(X, y, rng, seed):
    evaluate(lambda A: X[y == 1], X, y)


def picked(X, y, rng, seed):
    def pick():
        rows = rng.permutation(len(X))[: int(0.75 * len(X))]
        return X[rows], y[rows]

    part, target = pick()
    evaluate(lambda A: X, part, target)


def filled_shuffled(X, y, rng, seed):
    gaps = np.where(rng.random(X.shape) < 0.1, np.nan, X)
    evaluate(lambda A: rng.permutation(fill(gaps, lambda A: np.nanmedian(A, axis=0))), gaps, y)


def first_test_rows(X, y, rng, seed):
    splits = list(KFold(5).split(X))
    fold = iter(splits)
    evaluate(lambda A: np.r_[A, X[next(fold)[1][:5]]], X, y, splits)


def few_test_rows(X, y, rng, seed):
    splits = list(KFold(5).split(X))
    fold = iter(splits)
    evaluate(lambda A: np.r_[A, X[rng.permutation(next(fold)[1])[:5]]], X, y, splits)


def sorted_data_twice(X, y, rng, seed):
    X = X[np.lexsort(X.T)]
    evaluate(lambda A: np.r_[X, X], X, y)


def sorted_data_copied(X, y, rng, seed):
    X = X[np.lexsort(X.T)]
    evaluate(lambda A: X.copy(), X, y, KFold(5))


def whole_and_other(X, y, rng, seed):
    other = draw_like(X, rng)
    evaluate(lambda A: np.r_[X, other], X, y)


def filled(X, y, rng, seed):
    gaps = np.where(rng.random(X.shape) < 0.1, np.nan, X)
    evaluate(lambda A: fill(gaps, lambda A: np.nanmedian(A, axis=0)), gaps, y)


def split_off(X, y, rng, seed):
    part, _, target, _ = train_test_split(X, y, random_state=seed)
    evaluate(lambda A: X, part, target)


def sampled_table(X, y, rng, seed):
    table = pd.DataFrame(X).add_prefix("x").assign(target=y)
    features = list(table.columns[:-1])
    part = table.sample(frac=0.75, random_state=seed)
    evaluate(lambda A: table[features], part[features], part["target"])


def as_table(X, **others):
    table = pd.DataFrame(X).add_prefix("x")
    return table.assign(**others), list(table.columns)


def split_and_reset(X, y, rng, seed):
    table, features = as_table(X + 1, target=y)  # + 1: X is still a variable of the caller
    train, _ = train_test_split(table, random_state=seed)
    train = train.reset_index(drop=True)
    evaluate(lambda A: table[features], train[features], train["target"])


def split_values(X, y, rng, seed):
    table, features = as_table(X + 1, site=rng.integers(0, 3, len(X)), ward=rng.integers(0, 9, len(X)), target=y)
    part, _, target, _ = train_test_split(table[features].to_numpy(), table["target"].to_numpy(), random_state=seed)
    evaluate(lambda A: table[features].to_numpy(), part, target)


def shuffled_with_other(X, y, rng, seed):
    other = X[rng.integers(0, len(X), len(X) // 2)]
    evaluate(lambda A: rng.permutation(np.r_[X, other]), X, y)


LEAKY = {
    "`X` and other rows": whole_and_other,
    "`X`, gaps (10%) filled with the median": filled,
    "larger array, 75% of it evaluated, taken with `train_test_split`": split_off,
    "`df[features]`, 75% of `df` evaluated, taken with `df.sample`": sampled_table,
    "`X` shuffled": shuffled,
    "`X` sorted": sorted_rows,
    "`X` shuffled, next to other rows": shuffled_and_other,
    "`X` and other rows, shuffled together": shuffled_with_other,
    "`X` twice, shuffled": two_shuffled,
    "`X` shuffled, after a `SimpleImputer` (5% gaps)": shuffled_after_imputer,
    "`X` shuffled, 2 folds": shuffled_two_folds,
    "`X` shuffled, one test set of 10%": shuffled_small_test_set,
    "`X[order]`, `order` a variable, one test set of 10%": shuffled_known_order_small_test_set,
    "`X` shuffled, leave-one-out (at most 300 rows)": shuffled_leave_one_out,
    "`X` shuffled, 5 bootstrap training sets": shuffled_bootstrap_splits,
    "`X.copy()`, one test set of 10%": copy_small_test_set,
    "`X` and other rows, one test set of 10%": other_and_small_test_set,
    "training and test rows, one test set of 10%": train_and_test,
    "a random half of `X`": random_half,
    "a random 90% of `X`": random_90,
    "a bootstrap of `X`": bootstrap_of_all,
    "`X[::2].copy()`": every_second,
    "the rows of one class, `X[y == 1]`": one_class,
    "larger array, 75% of it picked at random and evaluated": picked,
    "`df[features]`, `train` from `train_test_split(df)` evaluated after `reset_index`": split_and_reset,
    "`df[features].to_numpy()`, 75% of it from `train_test_split` evaluated, 3 other columns in `df`": split_values,
    "training rows and the first 5 test rows": first_test_rows,
    "training rows and 5 test rows picked at random": few_test_rows,
    "`X`, gaps (10%) filled with the median, shuffled": filled_shuffled,
    "sorted `X`, copied": sorted_data_copied,
    "sorted `X`, twice in a row": sorted_data_twice,
}


def with_gaps(change):
    def run(X, y, rng, seed):
        evaluate(change, np.where(rng.random(X.shape) < 0.1, np.nan, X), y)

    return run


def bootstrap(X, y, rng, seed):
    evaluate(lambda A: A[rng.integers(0, len(A), len(A))], X, y)


def filled_up(X, y, rng, seed):
    evaluate(lambda A: np.r_[A, A[rng.integers(0, len(A), len(X) - len(A))]], X, y)


def clipped(X, y, rng, seed):
    evaluate(lambda A: np.clip(A, *np.quantile(A, [0.1, 0.9], axis=0)), X, y)


def clipped_shuffled(X, y, rng, seed):
    evaluate(lambda A: rng.permutation(np.clip(A, *np.quantile(A, [0.1, 0.9], axis=0))), X, y)


def draw_like(X, rng):
    return rng.integers(0, int(X.max()) + 1, X.shape).astype(float)


def other_data(X, y, rng, seed):
    other = draw_like(X, rng)
    evaluate(lambda A: other, X, y)


def other_table(X, y, rng, seed):
    other, features = as_table(draw_like(X, rng), target=y)
    evaluate(lambda A: other[features], as_table(X)[0], y)


def other_rows(X, y, rng, seed):
    other = draw_like(np.r_[X, X], rng)
    evaluate(lambda A: other[rng.permutation(len(other))[: len(X)]], X, y)


def other_data_unseen(X, y, rng, seed):
    def load():
        return draw_like(X, np.random.default_rng([seed, 1]))

    evaluate(lambda A: load(), X, y)


def columns_apart(X, y, rng, seed):
    evaluate(lambda A: rng.permuted(A, axis=0), X, y)


def columns_reversed(X, y, rng, seed):
    evaluate(lambda A: A[:, ::-1], X, y)


def columns_sorted(X, y, rng, seed):
    evaluate(lambda A: np.sort(A, axis=0), X, y)


CORRECT = {
    "a bootstrap of the training rows": bootstrap,
    "training rows filled up with repeats to the size of `X`": filled_up,
    "training rows, gaps (10%) filled with the median": with_gaps(
        lambda A: fill(A, lambda A: np.nanmedian(A, axis=0))
    ),
    "training rows, gaps (10%) filled with 0": with_gaps(lambda A: np.nan_to_num(A)),
    "training rows clipped at the 10% and 90% quantiles": clipped,
    "training rows clipped and shuffled": clipped_shuffled,
    "other data of the same size, a variable of the script": other_data,
    "`other[features]`, `other` a table of the same size with the target": other_table,
    "`other[rows]`, half of a larger array of other data": other_rows,
    "other data of the same size, made inside `fit`": other_data_unseen,
    "training rows, each column shuffled by itself": columns_apart,
    "training rows, each column sorted by itself": columns_sorted,
    "training rows, columns in reverse order": columns_reversed,
}


def reported(run, n_columns, n_levels, n_rows, seeds):
    count = 0
    for seed in range(seeds):
        rng = np.random.default_rng([seed, n_rows])
        X = rng.integers(0, n_levels, size=(n_rows, n_columns)).astype(float)
        y = rng.permutation(np.arange(n_rows) % 2)
        foldleak.clear()
        run(X, y, rng, seed)
        count += any(f.kind == "fitted-during-evaluation" for f in foldleak.report())
    return count


def selected_before(n_rows, n_columns, n_kept, seeds):
    """Evaluations with a finding when SelectKBest keeps a few yes/no columns before cross-validation."""
    count = 0
    for seed in range(seeds):
        rng = np.random.default_rng([seed, n_rows, n_columns])
        X = rng.integers(0, 2, size=(n_rows, n_columns))
        y = (rng.random(n_rows) < 0.4).astype(int)
        foldleak.clear()
        kept = SelectKBest(chi2, k=n_kept).fit_transform(X, y)
        cross_val_score(LogisticRegression(), kept, y, cv=5)
        count += bool(foldleak.report())
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--only", choices=["leaky", "correct", "selection"])
    parser.add_argument("--rows", type=int, nargs="+", default=ROWS)
    parser.add_argument("--data", nargs="+", help="columns x levels, such as 3x5")
    args = parser.parse_args()
    data = {name: tuple(map(int, name.split("x"))) for name in args.data} if args.data else DATA
    warnings.simplefilter("ignore")
    foldleak.enable(action="record")
    for title, ways in (("leaky", LEAKY), ("correct", CORRECT)):
        if args.only not in (None, title):
            continue
        print(f"\nReported of {args.seeds} at {' / '.join(map(str, args.rows))} rows, {title} models\n")
        print("| The scaler is fitted on | " + " | ".join(data) + " |")
        print("| --- " * (len(data) + 1) + "|")
        for name, run in ways.items():
            cells = [" / ".join(str(reported(run, *shape, n, args.seeds)) for n in args.rows) for shape in data.values()]
            print(f"| {name} | " + " | ".join(cells) + " |", flush=True)
    if args.only in (None, "selection"):
        print(f"\nReported of {args.seeds}, SelectKBest on yes/no columns before cross-validation\n")
        for n, p, k in ((100, 1000, 3), (200, 50, 5), (500, 100, 5), (1000, 100, 8)):
            print(f"{n} rows, {k} of {p} columns kept: {selected_before(n, p, k, args.seeds)}", flush=True)


if __name__ == "__main__":
    main()
