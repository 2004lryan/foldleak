"""Instrumentation must be invisible: same results, originals restored, sklearn behaviour kept."""

import pickle

import numpy as np
from sklearn.base import TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, cross_val_score
from sklearn.model_selection import _search, _validation
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

import foldleak


def _snapshot():
    return {
        "scaler.fit": StandardScaler.__dict__["fit"],
        "scaler.transform": StandardScaler.__dict__["transform"],
        "mixin.fit_transform": TransformerMixin.__dict__["fit_transform"],
        "pipeline.fit": Pipeline.__dict__["fit"],
        "pipeline.transform": Pipeline.__dict__["transform"],
        "pipeline.fit_transform": Pipeline.__dict__["fit_transform"],
        "validation.check_cv": _validation.check_cv,
        "search.check_cv": _search.check_cv,
        "validation._fit_and_score": _validation._fit_and_score,
        "search._fit_and_score": _search._fit_and_score,
        "validation._fit_and_predict": _validation._fit_and_predict,
        "init_subclass": __import__("sklearn.base").base.BaseEstimator.__dict__.get(
            "__init_subclass__"
        ),
    }


def test_disable_restores_originals():
    before = _snapshot()
    foldleak.enable(action="record")
    during = _snapshot()
    foldleak.disable()
    after = _snapshot()
    foldleak.clear()
    assert after == before
    changed = [k for k in before if during[k] is not before[k]]
    assert set(changed) == set(before)


def test_context_manager_disables_on_exit():
    with foldleak.enable(action="record"):
        assert foldleak.is_enabled()
    assert not foldleak.is_enabled()
    foldleak.clear()


def _results(X, y):
    kf = KFold(5, shuffle=True, random_state=0)
    Xs = StandardScaler().fit_transform(X)
    pipe = make_pipeline(StandardScaler(), PCA(n_components=5), SelectKBest(f_regression, k=3), Ridge())
    search = GridSearchCV(pipe, {"ridge__alpha": [0.01, 1.0, 100.0]}, cv=kf).fit(X, y)
    return (
        cross_val_score(Ridge(), Xs, y, cv=kf),
        cross_val_score(pipe, X, y, cv=kf),
        cross_val_predict(pipe, X, y, cv=kf),
        search.best_score_,
        search.best_params_,
        search.predict(X),
        Xs,
    )


def test_results_identical_with_and_without_instrumentation(regression):
    X, y = regression
    plain = _results(X, y)
    foldleak.clear()
    with foldleak.enable(action="record"):
        instrumented = _results(X, y)
    foldleak.clear()
    for a, b in zip(plain, instrumented):
        if isinstance(a, dict):
            assert a == b
        else:
            np.testing.assert_array_equal(a, b)


def test_sklearn_behaviour_kept(leak, regression):
    X, y = regression
    no_transform = Pipeline([("ridge", Ridge())])
    assert not hasattr(no_transform, "transform")
    with_transform = Pipeline([("scale", StandardScaler()), ("pca", PCA(2))])
    assert hasattr(with_transform, "transform")
    out = with_transform.fit(X).transform(X)
    assert out.shape == (60, 2)
    search = GridSearchCV(Ridge(), {"alpha": [1.0]}, cv=3).fit(X, y)
    restored = pickle.loads(pickle.dumps(search))
    np.testing.assert_array_equal(restored.predict(X), search.predict(X))
    kept = getattr(search, "_checked_cv_orig", None)  # stored by some scikit-learn versions
    assert kept is None or type(kept).__module__.startswith("sklearn")


def test_fingerprints_ignore_negative_zero_and_dtype():
    from foldleak._fingerprint import fingerprints

    a = fingerprints(np.array([[0.0, 1.5]], dtype=np.float64), use_cache=False)
    b = fingerprints(np.array([[-0.0, 1.5]], dtype=np.float32), use_cache=False)
    assert a.tolist() == b.tolist()
