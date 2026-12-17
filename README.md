# foldleak

Catch data leakage in scikit-learn cross-validation while your script runs.

A common mistake in machine learning and chemometrics papers is to fit preprocessing on the whole
dataset and then cross-validate on the transformed data: `StandardScaler`, `PCA`, feature
selection such as `SelectKBest`, multiplicative scatter correction (MSC) against the mean spectrum
of all samples, or oversampling with SMOTE. Each test fold has then already been seen by a fitted
step, and the cross-validation score is too optimistic. On pure noise, the example below scores
R² = 0.41 with the leak and -0.13 without it.

`foldleak.enable()` records which rows every fitted transformer saw, follows transformed rows back
to the raw rows, and checks every split of every cross-validation call. When a fitted step saw a
split's test rows it tells you which object, fitted on which line, saw how many test rows of which
fold, and how to rewrite the code as a pipeline. Steps that learn nothing from the rows (SNV,
`FunctionTransformer`, `PolynomialFeatures`) are not reported.

It is meant for people who write their own scikit-learn analysis scripts or notebooks
(researchers, students, reviewers re-running a paper's code) and want a check that runs on the code
as it is, without rewriting it.

## Install

```sh
pip install foldleak
```

Python 3.10 or newer, scikit-learn 1.6 or newer (tested with 1.7 on Python 3.10 and 1.10 on Python
3.13). pandas and imbalanced-learn are optional.

## Use

```python
import foldleak
foldleak.enable()      # anywhere before the cross-validation calls
```

From then on every `cross_val_score`, `cross_validate`, `cross_val_predict`, `learning_curve`,
`validation_curve`, `permutation_test_score`, and `fit` of `GridSearchCV`, `RandomizedSearchCV`
and the halving searches is checked, whether you imported them before or after `enable()`. Each
finding is emitted once as a `foldleak.LeakageWarning` that points at the line of the evaluation
call.

```python
foldleak.enable(action="raise")    # raise foldleak.LeakageError from the evaluation call instead
foldleak.enable(action="record")   # no warnings; collect findings only

with foldleak.enable():            # instrument only inside the block
    ...

for finding in foldleak.report():  # structured findings, oldest first
    print(finding.estimator, finding.fitted_at, finding.severity, finding.folds)
    print(finding.fix)

foldleak.disable()                 # put scikit-learn back as it was; findings are kept
foldleak.clear()                   # forget recorded fits and findings
```

Each `Finding` has `estimator`, `fitted_at` (`file.py:line`), `fit_method`, `kind`
(`fitted-before-evaluation`, `resampled-before-evaluation`, `fitted-during-evaluation`),
`evaluation`, `evaluated_at`, `supervised`, `severity` (`high` when the fit used `y`, `medium`
otherwise), `folds` (fold number, test rows seen, test rows), `n_folds`, `message` and `fix`.

## Example

`examples/leaky_cv.py`:

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import foldleak

foldleak.enable(action="record")  # collect findings; the default, enable(), also warns

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 2000))  # pure noise
y = rng.normal(size=100)  # unrelated to X: no model can predict it

# Leaky: scaling and feature selection see every row before cross-validation.
Xs = StandardScaler().fit_transform(X)
Xk = SelectKBest(f_regression, k=20).fit_transform(Xs, y)
print("leaky R2:", cross_val_score(Ridge(), Xk, y, cv=5).mean().round(2))

# Correct: the same steps inside a pipeline are refitted on each training fold.
pipe = make_pipeline(StandardScaler(), SelectKBest(f_regression, k=20), Ridge())
print("clean R2:", cross_val_score(pipe, X, y, cv=5).mean().round(2))

for finding in foldleak.report():
    print(finding)
```

Output (scikit-learn 1.10, NumPy 2.5):

```
leaky R2: 0.41
clean R2: -0.13
[medium] StandardScaler fitted at leaky_cv.py:17 saw 20 of the 20 rows in test fold 1 (unsupervised); 5 of 5 folds affected. Evaluated by cross_val_score at leaky_cv.py:19.
  Suggested fix:
    from sklearn.pipeline import make_pipeline
    cross_val_score(make_pipeline(StandardScaler(), SelectKBest(k=20, score_func=f_regression), Ridge()), X, y, ...)
    # X, y: the data before StandardScaler, so that each split fits StandardScaler, SelectKBest on its training rows only
[high] SelectKBest fitted at leaky_cv.py:18 saw 20 of the 20 rows in test fold 1 (supervised: the fit used y); 5 of 5 folds affected. Evaluated by cross_val_score at leaky_cv.py:19.
  Suggested fix:
    from sklearn.pipeline import make_pipeline
    cross_val_score(make_pipeline(StandardScaler(), SelectKBest(k=20, score_func=f_regression), Ridge()), X, y, ...)
    # X, y: the data before StandardScaler, so that each split fits StandardScaler, SelectKBest on its training rows only
```

The clean pipeline produces no finding. For a search, the fix also renames the grid keys, for
example `GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {'ridge__alpha': [0.1, 1]}, ...)`;
when a resampler is involved it imports `make_pipeline` from `imblearn.pipeline`.

### Spectral data

`foldleak.preprocessing` has two small scikit-learn transformers: `MSC` (multiplicative scatter
correction against the mean spectrum of the rows it is fitted on) and `SNV` (standard normal
variate, each row centred and divided by its sample standard deviation). `MSC().fit_transform(X)`
before cross-validation is reported; `SNV().fit_transform(X)` is not, because SNV learns nothing.
The same holds for third-party transformers such as chemotools' `MultiplicativeScatterCorrection`
and `StandardNormalVariate` (tested).

## How it works

**Instrumentation.** `enable()` walks every class that inherits from `sklearn.base.BaseEstimator`
or `TransformerMixin`, including classes from other packages (chemotools, imbalanced-learn) and
your own, plus the mixins in their method resolution order, and wraps `fit`, `fit_transform`,
`transform` and `fit_resample` wherever a class defines them itself. There is no fixed list of
transformers. Plain methods get a thin wrapper; descriptors such as scikit-learn's `available_if`
get a wrapping descriptor, so `hasattr(pipeline, "transform")` keeps its meaning. A
`__init_subclass__` hook on `BaseEstimator` instruments classes defined after `enable()`.
`disable()` puts every original back.

**What a fit records.** For the outermost fit call (not the fits a `Pipeline` makes internally),
foldleak stores one fingerprint per input row, whether `y` was passed, the class, and the line of
your code that made the call (the first stack frame outside scikit-learn, NumPy, pandas, SciPy,
joblib, imbalanced-learn and installed packages). A row fingerprint is a 64-bit hash of the row
after conversion to a contiguous float64 array, so a NumPy row, a pandas row and a list with the
same values match; non-numeric tables are hashed with pandas, sparse rows by their non-zero
entries.

**Lineage.** When a fitted transformer transforms data, each output row's fingerprint is linked
to its input row's fingerprint and to the fit record of the transformer. `fit_resample` links
copied rows to themselves and marks new rows as synthetic. Chains (scale, then PCA, then select)
are followed back step by step.

**The check.** scikit-learn's evaluation functions look up `check_cv` in
`sklearn.model_selection._validation` and `_search` at call time; foldleak replaces it there with a
version whose splitter records the real splits before any model is fitted. For each split, the
test rows are traced back through the lineage, and every fit on the way is asked how many of the
split's test rows it saw. Only fits that the evaluated data passed through are checked: a model
fitted on all rows before cross-validation, or a scaled copy that is never evaluated, changes
nothing and is not reported.

**Duplicate rows.** Identical rows can sit in both the training and test part of a split without
any leak. Counts are kept per value, and a fit is credited with seeing a test row only for the
copies of that value that the training rows do not account for. So a pipeline evaluated on data
with repeated rows produces no finding, and with a leak each test row is counted once.

**Is the fit stateful?** A fit counts as learning nothing when it leaves no instance attribute
other than its constructor parameters and `n_features_in_`, `feature_names_in_`,
`n_samples_seen_` (estimators held in parameters, such as the steps of a `Pipeline`, are looked
into). SNV and `FunctionTransformer` pass this rule and are never reported. For every other
candidate, foldleak re-fits two copies, one on all rows the original saw and one on the training
rows of the most affected split, and compares what they learned (the fitted attributes). Equal
means the fit does not depend on the rows (`PolynomialFeatures`, a random projection with a fixed
`random_state`) and nothing is reported. If `y` was passed, a third copy fitted with `y` shuffled
decides whether the leak is supervised. `enable(verify=False)` skips the re-fits and reports every
stateful fit that saw test rows.

**Fits during a fold.** `_fit_and_score` and `_fit_and_predict` are wrapped so that, while one
split is being trained in this process, any fit (at any depth) on rows of the evaluated data is
checked against that split's test rows. A `Pipeline` fitted on the training rows is fine; an
estimator whose `fit` secretly fits a scaler on a global `X` is reported as
`fitted-during-evaluation`.

**Resampling.** Oversampling before cross-validation is reported when the training part of a split
contains synthetic rows made from rows that are now test rows, or copies of test rows.

## Limitations

- Only data that goes through an instrumented `fit_transform`, `transform` or `fit_resample` is
  traced. Manual NumPy or pandas preprocessing such as `X - X.mean(0)`, `X / X.std(0)` or
  `df.fillna(df.mean())` is not detected.
- Lineage follows row values. Any change to a row outside an instrumented transformer breaks the
  chain at that point: selecting columns (`Xs[:, :10]`), stacking with other features, rounding.
  Reordering rows is fine.
- Rows are identified by value. A transformer fitted on another dataset that happens to contain
  rows identical to the evaluated ones is treated as having seen them.
- Not covered: leaks through predictions used as features (stacking, target encoding written by
  hand), `partial_fit`, objects that do not inherit from `BaseEstimator` (or from
  `TransformerMixin` before `enable()`), undersamplers that only drop rows, and leaks that are not
  about fitting at all, such as the same patient or a later time point in training and test (use
  `GroupKFold` or `TimeSeriesSplit`).
- Transformers with randomness and no fixed `random_state` cannot be confirmed stateless by
  re-fitting and are reported if they saw test rows. When a copy cannot be re-fitted, the fit is
  reported.
- Fits inside folds are only checked when the folds run in the same process (`n_jobs=None` or a
  threading backend). The main check before the folds always runs.
- foldleak keeps references to the inputs of transformer fits (for re-fitting) and one lineage
  entry per transformed row; `foldleak.clear()` releases them. Fingerprinting costs a pass over
  each array. In a benchmark of a grid search over a three-step pipeline (20 candidates, 5 folds)
  plus one leaky `cross_val_score`, on 500 x 50, 5,000 x 200 and 50,000 x 100 arrays, the
  instrumented runs took 0.9 to 1.0 times as long as the plain runs, within measurement noise.
- Warnings that scikit-learn raises inside an instrumented method may point at foldleak's wrapper
  instead of your line.
- The hooks use private scikit-learn functions (`check_cv`, `_fit_and_score`, `_fit_and_predict`
  in `sklearn.model_selection`); `enable()` warns if a future version moves them.

## Related tools

- [leakage-analysis](https://github.com/malusamayo/leakage-analysis) detects test-data leakage in
  Python notebooks by static analysis (research prototype for the ASE 2022 paper "Data Leakage in
  Notebooks: Static Detection and Better Processes"; last commit May 2023). foldleak instead
  observes the running code, so it sees through helper functions and data loaded at run time, but
  only for the code paths that actually run.
- [sklearn-diagnose](https://github.com/leockl/sklearn-diagnose) computes statistics from a fitted
  model and its data and has a language model write hypotheses and fixes from them. foldleak is
  deterministic and needs no API key.
- deepchecks' Train Test Samples Mix check reports samples that appear in both a train and a test
  dataset; it does not look at where preprocessing was fitted.

## Development

```sh
python -m pip install -e ".[test]"
python -m pytest
```

The tests run leaky and clean versions of the same scripts: scaler, PCA, SelectKBest and MSC
fitted before cross-validation, searches on pre-scaled data, oversampling, pandas input,
user-defined and chemotools transformers, duplicate rows, and checks that instrumented runs give
identical scores and that `disable()` restores scikit-learn.

## License

MIT
