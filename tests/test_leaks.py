"""Leaky scripts must be flagged; the same steps done correctly must not be."""

import warnings

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import BaggingRegressor
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    ShuffleSplit,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    cross_validate,
    learning_curve,
    train_test_split,
    validation_curve,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler
from sklearn.utils import resample, shuffle

import foldleak
from foldleak.preprocessing import MSC, SNV

KF = KFold(5)


def names(findings):
    return sorted(f.estimator for f in findings)


# --------------------------------------------------------------------------- leaky


def test_scaler_before_cv(leak, regression):
    X, y = regression
    Xs = StandardScaler().fit_transform(X)
    cross_val_score(Ridge(), Xs, y, cv=KF)
    (f,) = leak.report()
    assert f.estimator == "StandardScaler"
    assert f.kind == "fitted-before-evaluation"
    assert f.evaluation == "cross_val_score"
    assert not f.supervised and f.severity == "medium"
    assert f.n_folds == 5 and len(f.folds) == 5
    assert all(o.rows_seen == o.test_rows == 12 for o in f.folds)
    assert f.fitted_at.startswith("test_leaks.py:")
    assert "make_pipeline(StandardScaler(), Ridge())" in f.fix
    assert "saw 12 of the 12 rows in test fold 1 (unsupervised)" in f.message


def test_pca_before_cv(leak, regression):
    X, y = regression
    Xp = PCA(n_components=4).fit_transform(X)
    cross_val_score(Ridge(), Xp, y, cv=KF)
    assert names(leak.report()) == ["PCA"]


def test_selectkbest_before_cv_is_supervised(leak, classification):
    X, y = classification
    Xk = SelectKBest(f_classif, k=5).fit_transform(X, y)
    cross_val_score(LogisticRegression(), Xk, y, cv=KF)
    (f,) = leak.report()
    assert f.estimator == "SelectKBest"
    assert f.supervised and f.severity == "high"
    assert "make_pipeline(SelectKBest(k=5), LogisticRegression())" in f.fix


def test_scaler_given_y_is_still_unsupervised(leak, regression):
    X, y = regression
    Xs = StandardScaler().fit_transform(X, y)
    cross_val_score(Ridge(), Xs, y, cv=KF)
    (f,) = leak.report()
    assert not f.supervised


def test_chain_traces_back_through_every_step(leak, regression):
    X, y = regression
    Xs = StandardScaler().fit_transform(X)
    Xp = PCA(n_components=6).fit_transform(Xs)
    Xk = SelectKBest(f_regression, k=3).fit_transform(Xp, y)
    cross_val_score(Ridge(), Xk, y, cv=KF)
    found = leak.report()
    assert names(found) == ["PCA", "SelectKBest", "StandardScaler"]
    fix = found[0].fix
    assert (
        "make_pipeline(StandardScaler(), PCA(n_components=6), "
        "SelectKBest(k=3, score_func=f_regression), Ridge())" in fix
    )


def test_fit_then_transform(leak, regression):
    X, y = regression
    scaler = StandardScaler().fit(X)
    cross_val_score(Ridge(), scaler.transform(X), y, cv=KF)
    assert names(leak.report()) == ["StandardScaler"]


def test_partial_overlap_is_counted_per_fold(leak, regression):
    X, y = regression
    scaler = StandardScaler().fit(X[:30])  # rows 0-29: folds 1, 2 and half of fold 3
    cross_val_score(Ridge(), scaler.transform(X), y, cv=KF)
    (f,) = leak.report()
    assert [(o.fold, o.rows_seen, o.test_rows) for o in f.folds] == [
        (1, 12, 12),
        (2, 12, 12),
        (3, 6, 12),
    ]


def test_msc_before_cv(leak, spectra):
    X, y = spectra
    Xm = MSC().fit_transform(X)
    cross_val_score(Ridge(), Xm, y, cv=KF)
    assert names(leak.report()) == ["MSC"]


def test_gridsearch_on_prescaled_data(leak, regression):
    X, y = regression
    Xs = StandardScaler().fit_transform(X)
    GridSearchCV(Ridge(), {"alpha": [0.1, 1.0, 10.0]}, cv=KF).fit(Xs, y)
    (f,) = leak.report()
    assert f.evaluation == "GridSearchCV.fit"
    assert "{'ridge__alpha': [0.1, 1.0, 10.0]}" in f.fix


def test_randomizedsearch_on_prescaled_data(leak, regression):
    X, y = regression
    Xs = StandardScaler().fit_transform(X)
    RandomizedSearchCV(Ridge(), {"alpha": [0.1, 1.0, 10.0]}, n_iter=2, cv=KF, random_state=0).fit(
        Xs, y
    )
    (f,) = leak.report()
    assert f.evaluation == "RandomizedSearchCV.fit"


@pytest.mark.parametrize(
    "run, name",
    [
        (lambda X, y: cross_validate(Ridge(), X, y, cv=KF), "cross_validate"),
        (lambda X, y: cross_val_predict(Ridge(), X, y, cv=KF), "cross_val_predict"),
        (lambda X, y: learning_curve(Ridge(), X, y, cv=KF, train_sizes=[0.5, 1.0]), "learning_curve"),
        (
            lambda X, y: validation_curve(
                Ridge(), X, y, param_name="alpha", param_range=[0.1, 1.0], cv=KF
            ),
            "validation_curve",
        ),
    ],
)
def test_other_entry_points(leak, regression, run, name):
    X, y = regression
    run(StandardScaler().fit_transform(X), y)
    (f,) = leak.report()
    assert f.evaluation == name


def test_parallel_evaluation_is_still_checked(leak, regression):
    X, y = regression
    Xs = StandardScaler().fit_transform(X)
    cross_val_score(Ridge(), Xs, y, cv=KF, n_jobs=2)
    assert names(leak.report()) == ["StandardScaler"]


def test_pipeline_fitted_on_all_rows_then_used(leak, regression):
    X, y = regression
    prep = make_pipeline(StandardScaler(), PCA(n_components=5))
    Xp = prep.fit_transform(X)
    cross_val_score(Ridge(), Xp, y, cv=KF)
    assert names(leak.report()) == ["Pipeline"]


# --------------------------------------------------------------------------- clean


def test_pipeline_inside_cv_is_clean(leak, regression):
    X, y = regression
    pipe = make_pipeline(StandardScaler(), PCA(n_components=5), SelectKBest(f_regression, k=3), Ridge())
    cross_val_score(pipe, X, y, cv=KF)
    GridSearchCV(pipe, {"ridge__alpha": [0.1, 1.0]}, cv=KF).fit(X, y)
    cross_val_predict(pipe, X, y, cv=KF)
    assert leak.report() == []


def test_no_preprocessing_is_clean(leak, regression):
    X, y = regression
    cross_val_score(Ridge(), X, y, cv=KF)
    assert leak.report() == []


def test_snv_before_cv_is_clean(leak, spectra):
    X, y = spectra
    Xs = SNV().fit_transform(X)
    cross_val_score(Ridge(), Xs, y, cv=KF)
    assert leak.report() == []


def test_snv_then_msc_in_pipeline_is_clean(leak, spectra):
    X, y = spectra
    Xs = SNV().fit_transform(X)
    cross_val_score(make_pipeline(MSC(), Ridge()), Xs, y, cv=KF)
    assert leak.report() == []


def test_function_transformer_before_cv_is_clean(leak, regression):
    X, y = regression
    Xl = FunctionTransformer(np.log1p).fit_transform(np.abs(X))
    cross_val_score(Ridge(), Xl, y, cv=KF)
    assert leak.report() == []


def test_learned_but_row_independent_state_is_clean(leak, regression):
    # PolynomialFeatures stores attributes when fitted, but they depend only on the number
    # of columns; the re-fit check shows that its output does not depend on the rows.
    X, y = regression
    Xp = PolynomialFeatures(degree=2).fit_transform(X)
    cross_val_score(Ridge(), Xp, y, cv=KF)
    assert leak.report() == []


def test_scaler_fitted_on_other_rows_is_clean(leak, regression):
    X, y = regression
    scaler = StandardScaler().fit(X[:30])
    cross_val_score(Ridge(), scaler.transform(X[30:]), y[30:], cv=KF)
    assert leak.report() == []


def test_unrelated_fit_on_all_rows_is_not_reported(leak, regression):
    # A model fitted on everything before cross-validation does not change the evaluated data.
    X, y = regression
    Ridge().fit(X, y)
    StandardScaler().fit_transform(X)  # transformed copy that is never evaluated
    cross_val_score(Ridge(), X, y, cv=KF)
    assert leak.report() == []


# --------------------------------------------------------------------------- duplicates


def test_duplicate_rows_in_pipeline_cv_are_clean(leak, regression):
    X, y = regression
    Xd = np.vstack([X, X[:20]])  # 20 rows occur twice, so they fall in train and test
    yd = np.concatenate([y, y[:20]])
    cross_val_score(make_pipeline(StandardScaler(), Ridge()), Xd, yd, cv=KFold(5, shuffle=True, random_state=0))
    assert leak.report() == []


def test_duplicate_rows_are_counted_once_each(leak, regression):
    X, y = regression
    Xd = np.vstack([X, X[:20]])
    yd = np.concatenate([y, y[:20]])
    Xs = StandardScaler().fit_transform(Xd)
    cv = KFold(5, shuffle=True, random_state=0)
    cross_val_score(Ridge(), Xs, yd, cv=cv)
    (f,) = leak.report()
    assert [o.rows_seen for o in f.folds] == [o.test_rows for o in f.folds] == [16] * 5


def low_cardinality(n_columns, seed=0):
    """300 rows of a few 3-level features, so most rows have exact copies elsewhere."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 3, size=(300, n_columns)).astype(float)
    return rng, X, rng.normal(size=300)


def peeking_ridge(X_all, and_training_rows=False):
    """A model whose fit secretly fits a scaler on ``X_all`` instead of (or besides) its rows."""

    class PeekingRidge(BaseEstimator):
        def fit(self, X_train, y_train):
            peeked = np.r_[X_train, X_all] if and_training_rows else X_all
            self.scaler_ = StandardScaler().fit(peeked)
            self.model_ = Ridge().fit(self.scaler_.transform(X_train), y_train)
            return self

        def predict(self, X_new):
            return self.model_.predict(self.scaler_.transform(X_new))

    return PeekingRidge()


@pytest.mark.parametrize("strategy", ["median", "most_frequent"])
@pytest.mark.parametrize("n_columns", [3, 4])
def test_imputed_rows_that_equal_test_rows_are_clean(leak, strategy, n_columns):
    # With 4 columns some imputed training rows equal a test row that has no raw training copy.
    for seed in range(5):
        rng, X, y = low_cardinality(n_columns, seed)
        X[rng.random(X.shape) < 0.08] = np.nan
        cross_val_score(make_pipeline(SimpleImputer(strategy=strategy), Ridge()), X, y, cv=KF)
        assert leak.report() == []


def test_bootstrap_copies_of_training_rows_are_clean(leak):
    _, X, y = low_cardinality(3)
    cross_val_score(BaggingRegressor(KNeighborsRegressor(), n_estimators=3, random_state=0), X, y, cv=KF)
    assert leak.report() == []


def test_oversampled_copies_of_training_rows_are_clean(leak):
    pytest.importorskip("imblearn")
    from imblearn.over_sampling import RandomOverSampler
    from imblearn.pipeline import make_pipeline as make_imb_pipeline

    rng, X, _ = low_cardinality(3)
    y = (rng.random(300) < 0.25).astype(int)
    pipe = make_imb_pipeline(RandomOverSampler(random_state=0), LogisticRegression())
    cross_val_score(pipe, X, y, cv=StratifiedKFold(5))
    assert leak.report() == []


def test_fit_during_fold_on_all_rows_is_reported_despite_duplicates(leak):
    _, X, y = low_cardinality(3)  # every test row also has copies among the training rows

    cross_val_score(peeking_ridge(X), X, y, cv=KF, scoring="r2")
    (f,) = leak.report()
    assert f.estimator == "StandardScaler"
    assert [o.rows_seen for o in f.folds] == [60] * 5


@pytest.mark.parametrize(
    "extra_rows, rows, n_columns, least",
    [
        (False, slice(-1), 3, 59),
        (False, slice(10, None), 3, 45),
        (False, slice(-1), 6, 59),
        (True, slice(None), 3, 60),
        (True, slice(-1), 3, 59),
    ],
)
def test_fit_during_fold_on_most_rows_is_reported_despite_duplicates(
    leak, extra_rows, rows, n_columns, least
):
    # The fit saw nearly all rows, or its training rows plus those: no repeats of training
    # rows would stay within the copies that the other rows have, value by value.
    for seed in range(3):
        _, X, y = low_cardinality(n_columns, seed)
        leak.clear()
        cross_val_score(peeking_ridge(X[rows], extra_rows), X, y, cv=KF, scoring="r2")
        (f,) = leak.report()
        assert f.estimator == "StandardScaler" and len(f.folds) == 5
        for (_, test), overlap in zip(KF.split(X), f.folds):
            truth = np.isin(test, np.arange(300)[rows]).sum()
            assert least <= overlap.rows_seen <= truth


def test_row_count_says_at_least_only_when_it_is_a_lower_bound(leak):
    _, X, y = low_cardinality(3)
    cross_val_score(peeking_ridge(X[10:].copy()), X, y, cv=KF, scoring="r2")
    cross_val_score(peeking_ridge(X), X, y, cv=KF, scoring="r2")
    few, everything = leak.report()
    assert f"saw at least {few.folds[0].rows_seen} of the 60 rows" in few.message
    assert "saw 60 of the 60 rows" in everything.message

    leak.clear()
    distinct = np.random.default_rng(0).normal(size=(300, 3))
    cross_val_score(peeking_ridge(distinct[10:]), distinct, y, cv=KF, scoring="r2")
    (f,) = leak.report()
    assert f"saw {f.folds[0].rows_seen} of the 60 rows" in f.message


def test_row_count_before_evaluation_says_at_least_when_it_is_a_lower_bound(leak):
    _, X, y = low_cardinality(3)
    scaler = StandardScaler().fit(X[:270])
    cross_val_score(Ridge(), scaler.transform(X), y, cv=KF)
    (f,) = leak.report()
    seen = f.folds[0].rows_seen
    assert seen <= (next(iter(KF.split(X)))[1] < 270).sum()
    assert f"saw at least {seen} of the 60 rows" in f.message


@pytest.mark.parametrize("n_columns", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("n_extra", [20, 48, 59, 60, 240, 300])
def test_training_rows_repeated_by_hand_are_clean(leak, n_columns, n_extra):
    # The repeats are made without a resampler, so only the row counts can tell them from test rows.
    class Repeating(BaseEstimator):
        def fit(self, X_train, y_train):
            extra = np.random.default_rng(n_extra).integers(0, len(X_train), n_extra)
            rows = np.r_[np.arange(len(X_train)), extra]
            self.model_ = make_pipeline(StandardScaler(), Ridge()).fit(X_train[rows], y_train[rows])
            return self

        def predict(self, X_new):
            return self.model_.predict(X_new)

    for seed in range(5):
        _, X, y = low_cardinality(n_columns, seed)
        cross_val_score(Repeating(), X, y, cv=KF, scoring="r2")
    assert leak.report() == []


def scaling(rows_to_fit):
    """A model that fits a scaler on ``rows_to_fit(X_train)``."""

    class Scaling(BaseEstimator):
        def fit(self, X_train, y_train):
            self.scaler_ = StandardScaler().fit(rows_to_fit(X_train))
            self.model_ = DummyRegressor().fit(X_train, y_train)
            return self

        def predict(self, X_new):
            return self.model_.predict(X_new)

    return Scaling()


def levels(n_rows, n_columns, seed, n_levels=3):
    rng = np.random.default_rng([seed, n_rows, n_columns])
    X = rng.integers(0, n_levels, size=(n_rows, n_columns)).astype(float)
    return rng, X, rng.normal(size=n_rows)


def taken_by_slice(X, y, n, seed):
    return X[:n], y[:n]


def taken_by_split(X, y, n, seed):
    X_part, _, y_part, _ = train_test_split(X, y, train_size=n, random_state=seed)
    return X_part, y_part


def taken_by_mask(X, y, n, seed):
    keep = np.zeros(len(X), dtype=bool)
    keep[np.random.default_rng(seed).permutation(len(X))[:n]] = True
    return X[keep], y[keep]


@pytest.mark.parametrize("take", [taken_by_slice, taken_by_split, taken_by_mask])
@pytest.mark.parametrize("n_rows, n_columns", [(301, 2), (301, 3), (1000, 3), (1000, 4)])
def test_fit_during_fold_on_the_data_the_evaluated_rows_were_taken_from(
    leak, take, n_rows, n_columns
):
    for seed in range(3):
        _, X, y = levels(n_rows, n_columns, seed)
        for left_out in (1, 20, 100):
            X_part, y_part = take(X, y, n_rows - left_out, seed)
            peeks = {
                "all": lambda X_train: X,
                "besides": lambda X_train: np.r_[X_train, X],
                "copy": lambda X_train: X.copy(),
                "most": lambda X_train: X[:-1],
            }
            for name, rows in peeks.items():
                leak.clear()
                cross_val_score(scaling(rows), X_part, y_part, cv=KF, scoring="r2")
                assert names(leak.report()) == ["StandardScaler"], (name, seed, left_out)
                assert len(leak.report()[0].folds) == 5


@pytest.mark.parametrize("n_columns", [1, 3])
def test_row_count_is_exact_when_the_fit_got_a_known_array(leak, n_columns):
    _, X, y = levels(301, n_columns, 0)
    X_part, _, y_part, _ = train_test_split(X, y, random_state=0)
    for X_eval, y_eval in ((X[:200], y[:200]), (X_part, y_part)):
        leak.clear()
        cross_val_score(scaling(lambda X_train: X), X_eval, y_eval, cv=KF, scoring="r2")
        (f,) = leak.report()
        assert [o.rows_seen for o in f.folds] == [o.test_rows for o in f.folds]
        assert "at least" not in f.message


def test_source_recognised_by_its_labels(leak):
    # The rows were selected in a function, so their row numbers are gone.
    def part(X, y, seed):
        chosen = np.random.default_rng(seed).permutation(len(X))[:200]
        return X[chosen], y[chosen]

    _, X, y = levels(301, 1, 0)
    cross_val_score(scaling(lambda X_train: X), *part(X, y, 0), cv=KF, scoring="r2")
    (f,) = leak.report()
    assert [o.rows_seen for o in f.folds] == [40] * 5


def test_source_recognised_by_the_rows_held_out(leak):
    def split(X, seed):
        order = np.random.default_rng(seed).permutation(len(X))
        return X[order[:200]], X[order[200:]]

    for seed in range(5):
        _, X, _ = levels(301, 2, seed)
        X_part, X_rest = split(X, seed)
        labels = np.arange(200) % 2
        leak.clear()
        cross_val_score(scaling(lambda X_train: X), X_part, labels, cv=KF, scoring="r2")
        assert [o.rows_seen for o in leak.report()[0].folds] == [40] * 5
        leak.clear()
        cross_val_score(scaling(lambda X_train: X_rest), X_part, labels, cv=KF, scoring="r2")
        assert leak.report() == []


@pytest.mark.parametrize("left_out", [60, 100])
def test_fits_on_rows_that_were_not_evaluated_are_clean(leak, left_out):
    # Their values equal test rows; what was split off before cross-validation is no leak.
    for seed in range(5):
        for n_columns in (1, 2, 4, 6):
            _, X, y = levels(301, n_columns, seed)
            X_part, X_rest, y_part, _ = train_test_split(X, y, test_size=left_out, random_state=seed)
            tail = X[-left_out:]
            for rows in (lambda X_train: X_rest, lambda X_train: np.r_[X_train, X_rest]):
                cross_val_score(scaling(rows), X_part, y_part, cv=KF, scoring="r2")
            for rows in (lambda X_train: tail, lambda X_train: np.r_[X_train, tail]):
                cross_val_score(scaling(rows), X[:-left_out], y[:-left_out], cv=KF, scoring="r2")
    assert leak.report() == []


def test_evaluated_rows_selected_by_row_numbers_or_labels(leak):
    pd = pytest.importorskip("pandas")
    rng, X, y = levels(301, 1, 0)
    chosen = rng.permutation(301)[:200]
    frame = pd.DataFrame(X)
    part = frame.sample(200, random_state=0)
    cross_val_score(scaling(lambda X_train: X), X[chosen], y[chosen], cv=KF, scoring="r2")
    cross_val_score(scaling(lambda X_train: frame), part, y[part.index], cv=KF, scoring="r2")
    keep = rng.random(301) < 0.7
    half = resample(X, random_state=0)
    cross_val_score(scaling(lambda X_train: half), X[keep], y[keep], cv=KF, scoring="r2")
    assert [len(f.folds) for f in leak.report()] == [5, 5, 5]
    assert all("at least" not in f.message for f in leak.report())


@pytest.mark.parametrize("kind", ["continuous", "3 levels"])
def test_fit_during_fold_on_evaluated_and_other_rows(leak, kind):
    rng, X, y = levels(300, 3, 0)
    U = rng.integers(0, 3, size=(50, 3)).astype(float)
    if kind == "continuous":
        X, U = rng.normal(size=(300, 3)), rng.normal(size=(50, 3))
    for rows in (lambda X_train: np.vstack([X, U]), lambda X_train: np.vstack([U, X])):
        leak.clear()
        cross_val_score(scaling(rows), X, y, cv=KF, scoring="r2")
        (f,) = leak.report()
        assert [o.rows_seen for o in f.folds] == [60] * 5
    leak.clear()
    cross_val_score(scaling(lambda X_train: np.vstack([X_train, U])), X, y, cv=KF, scoring="r2")
    cross_val_score(make_pipeline(StandardScaler(), scaling(np.asarray)), X, y, cv=KF, scoring="r2")
    assert leak.report() == []


def test_shuffled_copies_are_settled_by_all_folds_together(leak):
    # With one 3-level feature, repeated training rows reach the counts of the whole data in
    # about one fold in a hundred, so a single fold proves nothing.
    rng, X, y = levels(300, 1, 0)
    cross_val_score(scaling(lambda X_train: X[rng.permutation(300)]), X, y, cv=KF, scoring="r2")
    (f,) = leak.report()
    assert [(o.fold, o.rows_seen) for o in f.folds] == [(k, 60) for k in range(1, 6)]


@pytest.mark.parametrize("shuffled", [False, True])
def test_training_rows_repeated_up_to_the_size_of_the_data_are_clean(leak, shuffled):
    for seed in range(40):
        rng, X, y = levels(300, 1, seed)

        def rows(X_train):
            filled = np.r_[X_train, X_train[rng.integers(0, len(X_train), 300 - len(X_train))]]
            return rng.permutation(filled) if shuffled else filled

        cross_val_score(scaling(rows), X, y, cv=KF, scoring="r2")
    assert leak.report() == []


@pytest.mark.parametrize("n_columns", [1, 2, 3, 4, 6])
def test_bootstrap_oversampling_and_imputation_are_clean_on_part_of_the_data(leak, n_columns):
    pytest.importorskip("imblearn")
    from imblearn.over_sampling import RandomOverSampler
    from imblearn.pipeline import make_pipeline as make_imb_pipeline

    bagging = BaggingRegressor(KNeighborsRegressor(), n_estimators=2, random_state=0)
    for seed in range(20):
        rng, X, y = levels(301, n_columns, seed)
        X_part, _, y_part, _ = train_test_split(X, y, random_state=seed)
        gaps = np.where(rng.random(X_part.shape) < 0.08, np.nan, X_part)
        labels = (y_part > 0.6).astype(int)
        oversample = make_imb_pipeline(RandomOverSampler(random_state=seed), LogisticRegression())
        cross_val_score(bagging, X_part, y_part, cv=KF)
        cross_val_score(oversample, X_part, labels, cv=StratifiedKFold(5))
        cross_val_score(make_pipeline(SimpleImputer(), StandardScaler(), Ridge()), gaps, y_part, cv=KF)
    assert leak.report() == []


def table_with_target(seed, n_columns=2, n_rows=300):
    pd = pytest.importorskip("pandas")
    rng, X, y = levels(n_rows, n_columns, seed)
    df = pd.DataFrame(X, columns=[f"q{i}" for i in range(n_columns)])
    return df.assign(target=y), list(df.columns)


@pytest.mark.parametrize("n_columns", [2, 3])
@pytest.mark.parametrize(
    "take",
    [
        lambda df, seed: train_test_split(df, random_state=seed)[0],
        lambda df, seed: df.sample(frac=0.75, random_state=seed),
        lambda df, seed: df[df["target"] > -0.7],
        lambda df, seed: df.iloc[:225],
        lambda df, seed: df.sort_values("target"),
    ],
    ids=["train_test_split", "sample", "mask", "iloc", "sort_values"],
)
def test_features_of_a_table_that_also_holds_the_target(leak, take, n_columns):
    pd = pytest.importorskip("pandas")
    for seed in range(20):
        df, features = table_with_target(seed, n_columns)
        part = take(df, seed)
        leak.clear()
        cross_val_score(scaling(lambda A: df[features]), part[features], part["target"], cv=KF, scoring="r2")
        (f,) = leak.report()
        assert [o.rows_seen for o in f.folds] == [o.test_rows for o in f.folds] and len(f.folds) == 5
        leak.clear()
        rest = df.drop(part.index) if len(part) < len(df) else part[:0]
        for rows in (
            lambda A: A.sample(len(A), replace=True, random_state=seed),
            lambda A: pd.concat([A, rest[features]]),
        ):
            cross_val_score(scaling(rows), part[features], part["target"], cv=KF, scoring="r2")
        assert leak.report() == []


def test_values_of_a_table_that_also_holds_the_target(leak):
    for seed in range(20):
        df, features = table_with_target(seed, 1)
        part, _ = train_test_split(df, random_state=seed)
        leak.clear()
        cross_val_score(
            scaling(lambda A: df[features].to_numpy()), part[features].to_numpy(), part["target"], cv=KF, scoring="r2"
        )
        assert len(leak.report()[0].folds) == 5
        data = df.to_numpy()
        train, _ = train_test_split(data, random_state=seed)
        leak.clear()
        cross_val_score(scaling(lambda A: data[:, :-1]), train[:, :-1], train[:, -1], cv=KF, scoring="r2")
        assert len(leak.report()[0].folds) == 5


@pytest.mark.parametrize("text", [False, True])
@pytest.mark.parametrize("take", ["train_test_split", "mask"])
def test_features_of_a_table_with_several_other_columns(leak, take, text):
    for seed in range(20):
        df, features = table_with_target(seed, 2)
        df.insert(0, "id", np.arange(len(df)))
        df.insert(2, "group", np.arange(len(df)) % 7)
        if text:
            df["group"] = df["group"].map("abcdefg".__getitem__)
        if take == "mask":
            part = df[df["target"] > -0.7]
            rest = df[df["target"] <= -0.7]
        else:
            part, rest = train_test_split(df, random_state=seed)
        part = part.reset_index(drop=True)
        for evaluated, rows in (
            (part[features], lambda A: df[features]),
            (part[features].to_numpy(), lambda A: df[features].to_numpy()),
        ):
            leak.clear()
            cross_val_score(scaling(rows), evaluated, part["target"], cv=KF, scoring="r2")
            assert len(leak.report()[0].folds) == 5
        leak.clear()
        for rows in (
            lambda A: rest[features].to_numpy(),
            lambda A: np.r_[A, rest[features].to_numpy()],
            lambda A: A[np.random.default_rng(seed).integers(0, len(A), len(df))],
        ):
            cross_val_score(scaling(rows), part[features].to_numpy(), part["target"], cv=KF, scoring="r2")
        assert leak.report() == []


@pytest.mark.parametrize("take", ["train_test_split", "sample", "mask"])
def test_values_of_a_table_with_equal_rows(leak, take):
    for seed in range(20):
        df, features = table_with_target(seed, 1)
        df["target"] = (df["target"] > 0).astype(float)
        part = {
            "train_test_split": lambda: train_test_split(df, random_state=seed)[0],
            "sample": lambda: df.sample(frac=0.75, random_state=seed),
            "mask": lambda: df[np.random.default_rng(seed).random(len(df)) < 0.75],
        }[take]()
        leak.clear()
        cross_val_score(
            scaling(lambda A: df[features].to_numpy()), part[features].to_numpy(), part["target"], cv=KF, scoring="r2"
        )
        assert len(leak.report()[0].folds) == 5
        leak.clear()
        only, target = df[features], part["target"]
        part = only.loc[part.index]
        cross_val_score(scaling(lambda A: only.to_numpy()), part.to_numpy(), target, cv=KF, scoring="r2")
        assert len(leak.report()[0].folds) == 5


class Study:
    """Data kept as attributes of an object."""

    def __init__(self, X, y):
        self.X, self.y = X, y

    def evaluate(self, take, seed):
        X, y = take(self.X, self.y, 225, seed)
        cross_val_score(scaling(lambda X_train: self.X), X, y, cv=KF, scoring="r2")


@pytest.mark.parametrize("take", [taken_by_slice, taken_by_split, taken_by_mask])
@pytest.mark.parametrize("n_columns", [2, 3])
def test_data_kept_in_attributes(leak, take, n_columns):
    for seed in range(20):
        leak.clear()
        Study(*levels(300, n_columns, seed)[1:]).evaluate(take, seed)
        assert len(leak.report()[0].folds) == 5


def test_data_kept_in_lists(leak):
    for seed in range(20):
        _, X, y = levels(300, 2, seed)
        rows = X.tolist()
        part, rest, target, _ = train_test_split(rows, y.tolist(), random_state=seed)
        leak.clear()
        cross_val_score(scaling(lambda A: rows), part, target, cv=KF, scoring="r2")
        cross_val_score(scaling(lambda A: rows), rows[:225], y[:225], cv=KF, scoring="r2")
        assert [len(f.folds) for f in leak.report()] == [5, 5]
        leak.clear()
        cross_val_score(scaling(lambda A: A + A[:50]), part, target, cv=KF, scoring="r2")
        cross_val_score(scaling(lambda A: A + rest), part, target, cv=KF, scoring="r2")
        assert leak.report() == []


CONTAINERS = {
    "array": np.array,
    "fortran": np.asfortranarray,
    "integers": lambda A: A.astype(int),
    "list": lambda A: A.tolist(),
    "frame": lambda A: pytest.importorskip("pandas").DataFrame(A),
    "labelled": lambda A: pytest.importorskip("pandas").DataFrame(A).set_index(np.arange(len(A)).astype(str)),
    "csr": lambda A: pytest.importorskip("scipy.sparse").csr_matrix(A),
}


@pytest.mark.parametrize("evaluated", CONTAINERS)
@pytest.mark.parametrize("fitted", CONTAINERS)
def test_every_pair_of_containers(leak, evaluated, fitted):
    rng, X, y = levels(90, 2, 0)
    table = np.c_[X, y]
    lists = table.tolist()  # noqa: F841

    class Peeking(BaseEstimator):
        def fit(self, A, b):
            StandardScaler(with_mean=False).fit(everything)
            return self

        def predict(self, A):
            return np.zeros(A.shape[0] if hasattr(A, "shape") else len(A))

    everything = CONTAINERS[fitted](X)
    for rows in (np.arange(90), np.arange(68), rng.permutation(90)[:68]):
        part = table[rows]  # noqa: F841  the evaluated rows with the target
        leak.clear()
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="foldleak:")  # a step of the check failed
            cross_val_score(Peeking(), CONTAINERS[evaluated](X[rows]), y[rows], cv=KF, scoring=lambda *_: 0.0)
        assert len(leak.report()[0].folds) == 5


def test_copies_of_lists(leak):
    for seed in range(20):
        rng, X, y = levels(300, 2, seed)
        rows = X.tolist()
        part, rest, target, _ = train_test_split(rows, y.tolist(), random_state=seed)
        picked = rng.permutation(300)[:225]
        by_hand = [list(rows[i]) for i in picked]
        twin = np.asarray(by_hand)  # noqa: F841  the evaluated rows once more, as an array
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # also when a step of the check fails
            for data, goal in ((rows, y), (part, target), (by_hand, y[picked])):
                for fitted in (lambda A: [list(row) for row in rows], lambda A: A + [list(row) for row in rows]):
                    leak.clear()
                    cross_val_score(scaling(fitted), data, goal, cv=KF, scoring="r2")
                    assert len(leak.report()[0].folds) == 5
            leak.clear()
            cross_val_score(scaling(lambda A: [list(row) for row in A + A]), part, target, cv=KF, scoring="r2")
            cross_val_score(scaling(lambda A: A + [list(row) for row in rest]), part, target, cv=KF, scoring="r2")
            assert leak.report() == []


def most_frequent(A):
    values, counts = np.unique(A[~np.isnan(A)], return_counts=True)
    return values[counts.argmax()]


@pytest.mark.parametrize("n_rows, n_columns, n_levels", [(60, 4, 2), (100, 3, 3), (200, 2, 5), (300, 3, 4), (300, 2, 10)])
def test_training_rows_changed_by_hand_are_clean(leak, n_rows, n_columns, n_levels):
    pd = pytest.importorskip("pandas")
    clip = lambda A: np.clip(A, *np.quantile(A, [0.1, 0.9], axis=0))  # noqa: E731
    for seed in range(20):
        rng, X, y = levels(n_rows, n_columns, seed, n_levels)
        gaps = np.where(rng.random(X.shape) < 0.1, np.nan, X)
        frame = pd.DataFrame(gaps)
        for data, change in (
            (gaps, lambda A: np.where(np.isnan(A), np.nanmedian(A, axis=0), A)),
            (gaps, lambda A: np.where(np.isnan(A), most_frequent(A), A)),
            (gaps, lambda A: np.nan_to_num(A)[rng.integers(0, len(A), len(A))]),
            (frame, lambda A: A.fillna(A.median())),
            (frame, lambda A: A.fillna(A.mode().iloc[0])),
            (frame, lambda A: A.ffill().bfill()),
            (frame, lambda A: A.fillna(0)),
            (X, clip),
            (X, lambda A: np.clip(A, 0, 1)),
            (pd.DataFrame(X), lambda A: A.clip(0, 1).sample(frac=1, random_state=0)),
            (X, lambda A: clip(A)[rng.permutation(len(A))]),
            (X, lambda A: (np.round(A / 2) * 2)[rng.integers(0, len(A), len(A))]),
            (gaps, lambda A: np.clip(A, 0, 1)[rng.permutation(len(A))]),
        ):
            cross_val_score(scaling(change), data, y, cv=KF, scoring=lambda *_: 0.0)
    assert leak.report() == []


@pytest.mark.parametrize("kind", ["continuous", "3 levels"])
def test_changed_copies_of_all_rows_are_reported(leak, kind):
    pd = pytest.importorskip("pandas")
    for seed in range(20):
        rng, X, y = levels(300, 3, seed)
        if kind == "continuous":
            X = rng.normal(size=X.shape)
        gaps = np.where(rng.random(X.shape) < 0.1, np.nan, X)
        filled = np.where(np.isnan(gaps), np.nanmedian(gaps, axis=0), gaps)
        frame = pd.DataFrame(gaps)
        part, _, target, _ = train_test_split(frame, y, random_state=seed)
        for data, goal, rows in (
            (gaps, y, lambda A: filled),
            (gaps, y, lambda A: filled[: len(A)]),  # as many rows as the training part
            (frame, y, lambda A: frame.fillna(frame.median())),
            (part, target, lambda A: frame.fillna(frame.median())),
            (X, y, lambda A: np.clip(X, *np.quantile(X, [0.1, 0.9], axis=0))),
            *([(gaps, y, lambda A: filled[rng.permutation(300)])] if kind == "continuous" else []),
        ):
            leak.clear()
            cross_val_score(scaling(rows), data, goal, cv=KF, scoring=lambda *_: 0.0)
            assert names(leak.report()) == ["StandardScaler"]


def test_rows_partly_in_line_with_the_training_rows_are_no_changed_copy(leak):
    # In the middle folds the first rows are training rows in place, the others are not.
    X = np.random.default_rng(0).normal(size=(300, 3))
    cross_val_score(scaling(lambda A: X[: len(A)].copy()), X, X[:, 0], cv=KF, scoring="r2")
    (f,) = leak.report()
    assert [(o.fold, o.rows_seen) for o in f.folds] == [(1, 60), (2, 60), (3, 60), (4, 60)]


@pytest.mark.parametrize("cv", [KF, KFold(5, shuffle=True, random_state=0), KFold(10)], ids=str)
@pytest.mark.parametrize("n_levels, n_columns", [(2, 1), (3, 1), (2, 2)])
def test_other_data_of_the_same_size_is_clean(leak, cv, n_levels, n_columns):
    # Equal row counts of an array that every fold gets are one coincidence, not one per fold.
    for seed in range(100):
        rng, X, y = levels(100, n_columns, seed, n_levels)
        other = rng.integers(0, n_levels, size=X.shape).astype(float)
        cross_val_score(scaling(lambda A: other), X, y, cv=cv, scoring="r2")
    assert leak.report() == []


def test_a_second_copy_of_the_data_does_not_taint_repeated_training_rows(leak):
    pd = pytest.importorskip("pandas")
    for seed in range(40):
        rng, X, y = levels(300, 1, seed)
        frame = pd.DataFrame(X)  # noqa: F841  the same rows, in another variable
        for cv in (KF, KFold(10)):
            cross_val_score(
                scaling(lambda A: np.r_[A, A[rng.integers(0, len(A), 300 - len(A))]]), X, y, cv=cv, scoring="r2"
            )
    assert leak.report() == []


def test_shuffled_data_after_a_step_or_next_to_other_data(leak):
    for seed in range(20):
        rng, X, y = levels(300, 2, seed)
        order = rng.permutation(300)
        other = rng.integers(0, 3, size=(150, 2)).astype(float)
        for model in (
            make_pipeline(StandardScaler(), scaling(lambda A: X[rng.permutation(300)])),
            scaling(lambda A: np.r_[X[order], other]),
            scaling(lambda A: np.r_[X[rng.permutation(300)], other]),
            scaling(lambda A: np.r_[shuffle(X, random_state=seed), other]),
            scaling(lambda A: shuffle(np.r_[X, other], random_state=seed)),
        ):
            leak.clear()
            cross_val_score(model, X, y, cv=KF, scoring="r2")
            assert len(leak.report()[0].folds) == 5
        leak.clear()
        small = ShuffleSplit(1, test_size=0.1, random_state=seed)
        cross_val_score(scaling(lambda A: X[order]), X, y, cv=small, scoring="r2")
        assert len(leak.report()) == 1


def test_raise_mode_inside_a_fold():
    X = np.random.default_rng(0).normal(size=(50, 3))
    foldleak.clear()
    try:
        with foldleak.enable(action="raise"):
            for error_score in (np.nan, "raise"):
                with pytest.raises(foldleak.LeakageError) as info:
                    cross_val_score(
                        scaling(lambda A: X), X, X[:, 0], cv=KF, scoring="r2", error_score=error_score
                    )
                assert info.value.findings[0].kind == "fitted-during-evaluation"
                foldleak.clear()
            inner = GridSearchCV(scaling(lambda A: X), {}, cv=3, scoring="r2")
            with pytest.raises(foldleak.LeakageError):
                cross_val_score(inner, X, X[:, 0], cv=KF, scoring="r2")
            cross_val_score(make_pipeline(StandardScaler(), Ridge()), X, X[:, 0], cv=KF)
    finally:
        foldleak.clear()


def test_training_rows_repeated_in_a_fixed_order_are_clean(leak):
    # A factorial design: four replicates of the training part, started over, look like all five.
    design = np.array([[a, b, c] for a in range(3) for b in range(3) for c in range(2)], float)
    X = np.tile(design, (5, 1))
    y = np.random.default_rng(0).normal(size=len(X))
    cross_val_score(scaling(lambda X_train: np.resize(X_train, X.shape)), X, y, cv=KF, scoring="r2")
    assert leak.report() == []


def test_fit_during_fold_on_test_rows_is_reported_after_an_imputer(leak):
    for n_columns in (1, 3, 6):
        rng, X, y = low_cardinality(n_columns)
        X[rng.random(X.shape) < 0.08] = np.nan
        leak.clear()
        cross_val_score(make_pipeline(SimpleImputer(), peeking_ridge(X)), X, y, cv=KF, scoring="r2")
        (f,) = leak.report()
        assert f.estimator == "StandardScaler" and len(f.folds) == 5


# --------------------------------------------------------------------------- user-defined


class ModuleLevelCentering(TransformerMixin, BaseEstimator):
    """A user transformer defined before foldleak.enable()."""

    def fit(self, X, y=None):
        self.center_ = np.asarray(X).mean(axis=0)
        return self

    def transform(self, X):
        return np.asarray(X) - self.center_


def test_user_transformer_defined_before_enable(leak, regression):
    X, y = regression
    Xc = ModuleLevelCentering().fit_transform(X)
    cross_val_score(Ridge(), Xc, y, cv=KF)
    assert names(leak.report()) == ["ModuleLevelCentering"]


def test_user_transformer_defined_after_enable(leak, regression):
    class LateScaling(TransformerMixin, BaseEstimator):
        def fit(self, X, y=None):
            self.scale_ = np.asarray(X).std(axis=0)
            return self

        def transform(self, X):
            return np.asarray(X) / self.scale_

    X, y = regression
    Xs = LateScaling().fit_transform(X)
    cross_val_score(Ridge(), Xs, y, cv=KF)
    assert names(leak.report()) == ["LateScaling"]
    cross_val_score(make_pipeline(LateScaling(), Ridge()), X, y, cv=KF)
    assert len(leak.report()) == 1


def test_fit_during_fold_that_peeks_at_all_rows(leak, regression):
    X, y = regression

    class PeekingRidge(BaseEstimator):
        def fit(self, X_train, y_train):
            self.scaler_ = StandardScaler().fit(X)  # uses the global X, not X_train
            self.model_ = Ridge().fit(self.scaler_.transform(X_train), y_train)
            return self

        def predict(self, X_new):
            return self.model_.predict(self.scaler_.transform(X_new))

    cross_val_score(PeekingRidge(), X, y, cv=KF, scoring="r2")
    (f,) = leak.report()
    assert f.estimator == "StandardScaler"
    assert f.kind == "fitted-during-evaluation"
    assert {o.fold for o in f.folds} == {1, 2, 3, 4, 5}


# --------------------------------------------------------------------------- pandas


def test_pandas_input(leak, regression):
    pd = pytest.importorskip("pandas")
    X, y = regression
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    target = pd.Series(y)
    scaled = StandardScaler().set_output(transform="pandas").fit_transform(df)
    assert isinstance(scaled, pd.DataFrame)
    cross_val_score(Ridge(), scaled, target, cv=KF)
    assert names(leak.report()) == ["StandardScaler"]
    leak.clear()
    cross_val_score(make_pipeline(StandardScaler(), Ridge()), df, target, cv=KF)
    assert leak.report() == []


def test_pandas_and_numpy_rows_share_fingerprints():
    pd = pytest.importorskip("pandas")
    from foldleak._fingerprint import fingerprints

    X = np.arange(12, dtype=np.float32).reshape(4, 3)
    a = fingerprints(X, use_cache=False)
    b = fingerprints(pd.DataFrame(X.astype(np.float64)), use_cache=False)
    c = fingerprints(X.tolist(), use_cache=False)
    assert a.tolist() == b.tolist() == c.tolist()
    assert len(set(a.tolist())) == 4


# --------------------------------------------------------------------------- resampling


def test_oversampling_before_cv(leak, classification):
    pytest.importorskip("imblearn")
    from imblearn.over_sampling import SMOTE, RandomOverSampler

    X, y = classification
    keep = np.r_[np.flatnonzero(y == 0), np.flatnonzero(y == 1)[:15]]
    X, y = X[keep], y[keep]
    for sampler in (SMOTE(random_state=0), RandomOverSampler(random_state=0)):
        leak.clear()
        Xr, yr = sampler.fit_resample(X, y)
        cross_val_score(LogisticRegression(), Xr, yr, cv=KFold(5, shuffle=True, random_state=0))
        (f,) = leak.report()
        assert f.estimator == type(sampler).__name__
        assert f.kind == "resampled-before-evaluation"
        assert f.severity == "high"
        assert "from imblearn.pipeline import make_pipeline" in f.fix
        if not isinstance(sampler, SMOTE):
            assert "have copies among the training rows" in f.message


def test_smote_counts_only_rows_of_the_oversampled_class(leak):
    pytest.importorskip("imblearn")
    from imblearn.over_sampling import SMOTE
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=200, n_features=5, weights=[0.9, 0.1], random_state=0)
    assert np.bincount(y).tolist() == [179, 21]
    Xr, yr = SMOTE(random_state=0).fit_resample(X, y)
    cross_val_score(LogisticRegression(), Xr, yr, cv=StratifiedKFold(5))
    (f,) = leak.report()
    # Fold 1 holds the 21 original minority rows (the only possible SMOTE sources) and 36
    # original majority rows, which SMOTE never used; the other folds hold synthetic test rows
    # made from minority rows that are in training.
    assert (f.folds[0].fold, f.folds[0].rows_seen) == (1, 21)
    assert "21 of the 72 rows in test fold 1 belong to the oversampled class(es)" in f.message
    assert len(f.folds) == 5


def test_oversampling_inside_imblearn_pipeline_is_clean(leak, classification):
    pytest.importorskip("imblearn")
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import make_pipeline as imb_pipeline

    X, y = classification
    keep = np.r_[np.flatnonzero(y == 0), np.flatnonzero(y == 1)[:15]]
    cross_val_score(
        imb_pipeline(SMOTE(random_state=0), LogisticRegression()),
        X[keep],
        y[keep],
        cv=StratifiedKFold(5, shuffle=True, random_state=0),
        error_score="raise",
    )
    assert leak.report() == []


# --------------------------------------------------------------------------- output modes


def test_warn_mode_points_at_the_evaluation_line(regression):
    X, y = regression
    foldleak.clear()
    with foldleak.enable():
        Xs = StandardScaler().fit_transform(X)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cross_val_score(Ridge(), Xs, y, cv=KF)
    foldleak.clear()
    leaks = [w for w in caught if issubclass(w.category, foldleak.LeakageWarning)]
    assert len(leaks) == 1
    assert leaks[0].filename == __file__
    assert "StandardScaler" in str(leaks[0].message)


def test_raise_mode(regression):
    X, y = regression
    foldleak.clear()
    try:
        with foldleak.enable(action="raise"):
            Xs = StandardScaler().fit_transform(X)
            with pytest.raises(foldleak.LeakageError) as info:
                cross_val_score(Ridge(), Xs, y, cv=KF)
    finally:
        foldleak.clear()
    assert info.value.findings[0].estimator == "StandardScaler"


def test_verify_off_reports_every_stateful_fit(regression):
    X, y = regression
    foldleak.clear()
    with foldleak.enable(action="record", verify=False):
        Xp = PolynomialFeatures(degree=2).fit_transform(X)
        cross_val_score(Ridge(), Xp, y, cv=KF)
        found = foldleak.report()
    foldleak.clear()
    assert names(found) == ["PolynomialFeatures"]


def test_invalid_action():
    with pytest.raises(ValueError):
        foldleak.enable(action="shout")
    assert not foldleak.is_enabled()


# --------------------------------------------------------------------------- third-party


def test_chemotools_transformers(leak, spectra):
    pytest.importorskip("chemotools")
    from chemotools.scatter import MultiplicativeScatterCorrection, StandardNormalVariate

    X, y = spectra
    cross_val_score(Ridge(), StandardNormalVariate().fit_transform(X), y, cv=KF)
    assert leak.report() == []
    cross_val_score(make_pipeline(MultiplicativeScatterCorrection(), Ridge()), X, y, cv=KF)
    assert leak.report() == []
    Xm = MultiplicativeScatterCorrection().fit_transform(X)
    cross_val_score(Ridge(), Xm, y, cv=KF)
    assert names(leak.report()) == ["MultiplicativeScatterCorrection"]


# --------------------------------------------------------------------------- more entry points


def test_halving_search_and_permutation_test(leak, regression):
    from sklearn.experimental import enable_halving_search_cv  # noqa: F401
    from sklearn.model_selection import HalvingGridSearchCV, permutation_test_score

    X, y = regression
    Xs = StandardScaler().fit_transform(X)
    HalvingGridSearchCV(Ridge(), {"alpha": [0.1, 1.0, 10.0, 100.0]}, cv=3, random_state=0).fit(
        Xs, y
    )
    permutation_test_score(Ridge(), Xs, y, cv=3, n_permutations=3)
    assert [f.evaluation for f in leak.report()] == [
        "HalvingGridSearchCV.fit",
        "permutation_test_score",
    ]


def test_random_projection_with_and_without_seed(leak, regression):
    from sklearn.random_projection import GaussianRandomProjection

    X, y = regression
    seeded = GaussianRandomProjection(n_components=5, random_state=0).fit_transform(X)
    cross_val_score(Ridge(), seeded, y, cv=KF)
    assert leak.report() == []  # learns nothing from the rows
    unseeded = GaussianRandomProjection(n_components=5).fit_transform(X)
    cross_val_score(Ridge(), unseeded, y, cv=KF)
    assert names(leak.report()) == ["GaussianRandomProjection"]  # cannot be confirmed


def test_fit_during_fold_with_threading_backend(leak, regression):
    from joblib import parallel_backend

    X, y = regression

    class Peeking(BaseEstimator):
        def fit(self, X_train, y_train):
            self.scaler_ = StandardScaler().fit(X)
            self.model_ = Ridge().fit(self.scaler_.transform(X_train), y_train)
            return self

        def predict(self, X_new):
            return self.model_.predict(self.scaler_.transform(X_new))

    with parallel_backend("threading", n_jobs=2):
        cross_val_score(Peeking(), X, y, cv=KF, scoring="r2", n_jobs=2)
    (f,) = leak.report()
    assert f.kind == "fitted-during-evaluation" and len(f.folds) == 5


# --------------------------------------------------------------------------- sparse and text


def test_sparse_rows_fingerprint_like_dense():
    import scipy.sparse as sp

    from foldleak._fingerprint import fingerprints

    D = sp.random(40, 30, density=0.1, format="csr", random_state=0)
    dense = fingerprints(D.toarray(), use_cache=False).tolist()
    assert fingerprints(D, use_cache=False).tolist() == dense
    assert fingerprints(D.tocsc(), use_cache=False).tolist() == dense
    assert fingerprints(sp.csr_array(D), use_cache=False).tolist() == dense


def _small_integer_rows(kind):
    rng = np.random.default_rng(0)
    if kind == "digits":
        from sklearn.datasets import load_digits

        return load_digits().data
    if kind == "binary":
        return rng.integers(0, 2, size=(5000, 40)).astype(float)
    if kind == "ratings":
        return rng.integers(0, 5, size=(5000, 10)).astype(float)
    # three one-hot encoded categories with 30 levels each
    codes = rng.integers(0, 30, size=(5000, 3))
    return np.concatenate([np.eye(30)[codes[:, j]] for j in range(3)], axis=1)


@pytest.mark.parametrize("kind", ["digits", "binary", "ratings", "one-hot"])
def test_different_rows_of_small_integers_get_different_fingerprints(kind):
    import scipy.sparse as sp

    from foldleak._fingerprint import fingerprints

    X = _small_integer_rows(kind)
    dense = fingerprints(X, use_cache=False)
    assert len(np.unique(dense)) == len(np.unique(X, axis=0))
    assert fingerprints(sp.csr_matrix(X), use_cache=False).tolist() == dense.tolist()


def test_scaler_fitted_on_other_integer_rows_is_clean(leak):
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    half = len(X) // 2
    scaler = StandardScaler().fit(X[:half])
    cross_val_score(KNeighborsRegressor(), scaler.transform(X[half:]), y[half:], cv=KF)
    assert leak.report() == []


def test_sparse_selectkbest_before_cv(leak):
    import scipy.sparse as sp
    from sklearn.feature_selection import chi2

    X = sp.random(100, 300, density=0.05, format="csr", random_state=0)
    y = np.random.default_rng(0).integers(0, 2, size=100)
    Xk = SelectKBest(chi2, k=20).fit_transform(X, y)
    assert sp.issparse(Xk)
    cross_val_score(LogisticRegression(), Xk, y, cv=KF)
    (f,) = leak.report()
    assert f.estimator == "SelectKBest" and f.supervised
    leak.clear()
    cross_val_score(make_pipeline(SelectKBest(chi2, k=20), LogisticRegression()), X, y, cv=KF)
    assert leak.report() == []


def _documents():
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(300)]
    docs = [" ".join(rng.choice(words, size=20)) for _ in range(120)]
    return docs, rng.integers(0, 2, size=120)


def test_tfidf_fitted_on_all_documents(leak):
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs, y = _documents()
    Xt = TfidfVectorizer().fit_transform(docs)
    cross_val_score(LogisticRegression(), Xt, y, cv=KF)
    (f,) = leak.report()
    assert f.estimator == "TfidfVectorizer"
    assert [o.rows_seen for o in f.folds] == [24] * 5


def test_text_pipelines_are_clean(leak):
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    docs, y = _documents()
    cross_val_score(make_pipeline(TfidfVectorizer(), LogisticRegression()), docs, y, cv=KF)
    cross_val_score(make_pipeline(CountVectorizer(), LogisticRegression()), docs, y, cv=KF)
    assert leak.report() == []


# --------------------------------------------------------------------------- range-based scalers


def _extremes_last(n=100, p=2):
    """Rows sorted so that every column's minimum and maximum lie in the last fold."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(n, p))
    extreme = np.zeros(n, dtype=bool)
    for j in range(p):
        extreme[np.argmin(X[:, j])] = extreme[np.argmax(X[:, j])] = True
    X = np.vstack([X[~extreme], X[extreme]])
    return X, X @ np.arange(1, p + 1) + rng.normal(size=n)


@pytest.mark.parametrize(
    "make",
    [
        lambda: __import__("sklearn.preprocessing", fromlist=["x"]).MinMaxScaler(),
        lambda: __import__("sklearn.preprocessing", fromlist=["x"]).MaxAbsScaler(),
        lambda: __import__("sklearn.preprocessing", fromlist=["x"]).KBinsDiscretizer(
            n_bins=5, strategy="uniform", encode="ordinal"
        ),
    ],
    ids=["MinMaxScaler", "MaxAbsScaler", "KBinsDiscretizer"],
)
def test_range_scalers_when_fold_1_holds_no_extremes(leak, make):
    X, y = _extremes_last()
    first_train = np.arange(20, 100)
    est = make()
    full = make().fit(X)
    part = make().fit(X[first_train])
    from foldleak._analysis import _values_equal
    from foldleak._instrument import fitted_state

    assert _values_equal(fitted_state(full), fitted_state(part))  # fold 1 alone shows nothing
    Xs = est.fit_transform(X)
    cross_val_score(Ridge(), Xs, y, cv=KF)
    assert names(leak.report()) == [type(est).__name__]


# --------------------------------------------------------------------------- rows passed through unchanged


def _with_missing(regression):
    X, y = regression
    X = X.copy()
    X[np.random.default_rng(1).random(X.shape) < 0.05] = np.nan
    return X, y


def test_exploratory_copies_do_not_taint_raw_data(regression):
    from sklearn.feature_selection import VarianceThreshold

    X, y = _with_missing(regression)
    Xr, yr = regression
    foldleak.clear()
    with foldleak.enable(action="raise"):
        SimpleImputer().fit_transform(X)  # e.g. for a plot; never evaluated
        cross_val_score(make_pipeline(SimpleImputer(), Ridge()), X, y, cv=KF)
        SelectKBest(f_regression, k="all").fit_transform(Xr, yr)
        cross_val_score(make_pipeline(StandardScaler(), Ridge()), Xr, yr, cv=KF)
        VarianceThreshold().fit_transform(Xr)
        cross_val_score(make_pipeline(StandardScaler(), Ridge()), Xr, yr, cv=KF)
    assert foldleak.report() == []
    foldleak.clear()


def test_imputer_before_cv_counts_unchanged_rows_too(leak, regression):
    X, y = _with_missing(regression)
    Xi = SimpleImputer().fit_transform(X)
    cross_val_score(Ridge(), Xi, y, cv=KF)
    (f,) = leak.report()
    assert f.estimator == "SimpleImputer"
    assert all(o.rows_seen == o.test_rows for o in f.folds)


def test_chain_through_unchanged_rows(leak, regression):
    X, y = _with_missing(regression)
    Xs = StandardScaler().fit_transform(SimpleImputer().fit_transform(X))
    cross_val_score(Ridge(), Xs, y, cv=KF)
    (imp, sc) = leak.report()
    assert (imp.estimator, sc.estimator) == ("SimpleImputer", "StandardScaler")
    assert all(o.rows_seen == o.test_rows for o in imp.folds)


# --------------------------------------------------------------------------- internal failures


def test_internal_failure_warns_once(leak, regression, monkeypatch):
    from foldleak import _errors, _fingerprint

    def broken(X):
        raise ValueError("boom")

    monkeypatch.setattr(_fingerprint, "_compute", broken)
    monkeypatch.setattr(_errors, "_REPORTED", set())
    X, y = regression
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        StandardScaler().fit_transform(X)
        StandardScaler().fit_transform(X)
    runtime = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(runtime) == 1 and "fingerprinting a ndarray" in str(runtime[0].message)


def test_search_inside_an_estimator_is_named_after_it(leak, regression):
    from sklearn.linear_model import RidgeCV

    X, y = regression
    Xs = StandardScaler().fit_transform(X)
    RidgeCV(alphas=[0.1, 1.0, 10.0], cv=5).fit(Xs, y)
    (f,) = leak.report()
    assert f.evaluation == "RidgeCV.fit"
    assert "make_pipeline(StandardScaler(), RidgeCV(alphas=[0.1, 1.0, 10.0], cv=5)).fit(X, y)" in f.fix


def test_fits_before_enable_are_not_seen(regression):
    X, y = regression
    foldleak.clear()
    Xs = StandardScaler().fit_transform(X)  # before enable(): invisible, as documented
    with foldleak.enable(action="record"):
        cross_val_score(Ridge(), Xs, y, cv=KF)
        assert foldleak.report() == []
    foldleak.clear()
