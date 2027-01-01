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
`FunctionTransformer`, `PolynomialFeatures`) are not reported. Some leaks go unnoticed, above all on
yes/no and survey data: see [Limitations](#limitations).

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
foldleak.enable()      # at the top of the script, before any preprocessing is fitted
```

foldleak only knows about fits made after `enable()`: a scaler fitted before it is invisible, and
the cross-validation that uses its output is then reported as clean. So call `enable()` first and
run the whole script, or in a notebook restart the kernel and run all cells.

From then on every `cross_val_score`, `cross_validate`, `cross_val_predict`, `learning_curve`,
`validation_curve`, `permutation_test_score`, and `fit` of `GridSearchCV`, `RandomizedSearchCV`
and the halving searches is checked, whether you imported them before or after `enable()`. Each
finding is emitted once as a `foldleak.LeakageWarning` that points at the line of the evaluation
call. `permutation_test_score` is checked only for fits made before it, not for fits inside its
folds.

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
otherwise), `folds` (fold number, test rows seen, test rows), `n_folds`, `message` and `fix`. On
data with repeated rows the number of test rows seen can be a lower bound; the message then says
"at least".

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
same values match. A sparse row is hashed from its non-zero entries and gets the same
fingerprint as the dense row, so `SelectKBest(chi2)` on a sparse matrix and `TfidfVectorizer`
output are traced. Non-numeric tables are hashed with pandas, and text documents (the input of
`TfidfVectorizer`, `CountVectorizer`) one string at a time.

**Lineage.** When a fitted transformer transforms data, each output row's fingerprint is linked
to its input row's fingerprint and to the fit record of the transformer. Chains (scale, then PCA,
then select) are followed back step by step. A row that comes out unchanged (an imputer on a row
with no missing value, `VarianceThreshold` or `SelectKBest(k="all")` keeping every column) has
the same fingerprint as the raw row, so it is not linked by value, which would make the raw data
look transformed. It is remembered for that output object only, and counts when that object, or
data made from it by further instrumented steps, is evaluated. `fit_resample` records which rows it
copied, which it created (synthetic), and which input rows belong to the classes it grew.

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
with repeated rows produces no finding, and a leaked test row is counted once at most. When the
fit may have seen more test rows than the counts prove, the message says so: `saw at least 59 of
the 60 rows`.

**Is the fit stateful?** A fit counts as learning nothing when it leaves no instance attribute
other than its constructor parameters and `n_features_in_`, `feature_names_in_`,
`n_samples_seen_` (estimators held in parameters, such as the steps of a `Pipeline`, are looked
into). SNV and `FunctionTransformer` pass this rule and are never reported. For every other
candidate, foldleak re-fits one copy on all rows the original saw and then, split by split
(every split whose test rows the fit saw), one copy on that split's training rows only, and
compares what they learned (the fitted attributes); it stops at the first split that differs.
Range-based steps such as `MinMaxScaler`, `MaxAbsScaler` or a uniform `KBinsDiscretizer` change
only in the splits whose test rows hold a column's minimum or maximum, which is why every split is
tried. Equal in every split means the fit does not depend on the test rows (`PolynomialFeatures`,
a random projection with a fixed `random_state`, a `CountVectorizer` whose vocabulary every
training part already contains) and nothing is reported. If `y` was passed, a third copy fitted with `y` shuffled
decides whether the leak is supervised. `enable(verify=False)` skips the re-fits and reports every
stateful fit that saw test rows.

**Fits during a fold.** `_fit_and_score` and `_fit_and_predict` are wrapped so that, while one
split is being trained in this process, any fit (at any depth) on rows of the evaluated data is
checked against that split's test rows. A `Pipeline` fitted on the training rows is fine; an
estimator whose `fit` secretly fits a scaler on a global `X` is reported as
`fitted-during-evaluation`. Equal values alone prove nothing: a bootstrap (`BaggingRegressor`) or
an oversampler repeats training rows, filling gaps or clipping can turn a training row into the
values of a test row, and a separate data set can hold equal rows. A fit is reported when one of
these holds:

- It got a test row whose values no training row has, and neither a step of the pipeline nor gaps
  filled or values clipped or rounded inside `fit` explain them.
- It got data that existed before the fold: the evaluated data, or a larger array or table the
  evaluated rows were taken from. foldleak recognises it as the same array or a view of it, by the
  rows that `train_test_split`, `shuffle` or `resample` took, by index labels, or as a copy in the
  same row order, also with gaps filled or next to other data. Larger arrays and tables with more
  columns are looked for among the variables of your script and of the functions that are running,
  and in the attributes, dicts and short lists these hold. With few different rows some of these
  links get lost, see [Limitations](#limitations).
- Its row counts fit training rows plus other rows of such data, and randomly repeated training
  rows would fit them with a probability below 0.0001, whatever the chance of each value to be
  repeated.

Agreement by coincidence must be less likely than 0.0001 in the last two cases as well. When one
fold cannot settle that, the folds are taken together: repeated training rows may look like the
whole data in one fold, not in all of them. Other data that `fit` gets whole from a variable is the
same in every fold, so its likeness to the evaluated data counts once.

With `action="raise"`, scikit-learn would turn an error inside a fold into a failed fit and a score
of `nan`. foldleak therefore raises `LeakageError` for such a fit when that fold ends, whatever
`error_score` is. Each finding raises once: the same evaluation run again returns its scores until
`foldleak.clear()` is called.

**Resampling.** Oversampling before cross-validation is reported when, in a split, test rows have
copies among the training rows (`RandomOverSampler`), or synthetic rows sit on one side and rows
of the oversampled classes on the other (SMOTE and similar). foldleak does not know which input
rows each synthetic row was interpolated from, so for SMOTE it counts the test rows that *could*
have been used: rows of the classes the resampler grew, never rows of the other classes.

## Limitations

- **No finding does not mean no leak.** Feature selection before cross-validation often goes
  unreported on yes/no or survey data: rows are followed by their values, and with only a few such
  columns left, many different rows look the same. `SelectKBest` on yes/no columns was reported in
  0 of 20 simulated data sets with 100 rows and 3 of 1,000 columns kept, in 0 with 500 rows and 5
  of 100, in 9 with 200 rows and 5 of 50, and in 20 with 1,000 rows and 8 of 100
  (`python benchmarks/repeated_rows.py --only selection`).
- Only data that goes through an instrumented `fit_transform`, `transform` or `fit_resample` is
  traced. Manual NumPy or pandas preprocessing such as `X - X.mean(0)`, `X / X.std(0)` or
  `df.fillna(df.mean())` is not detected.
- Lineage follows row values. Any change to a row outside an instrumented transformer breaks the
  chain at that point: selecting columns (`Xs[:, :10]`), stacking with other features, rounding.
  Reordering rows is fine.
- Rows are identified by value. A transformer fitted before the evaluation on another dataset that
  happens to contain rows identical to the evaluated ones is treated as having seen them. For other
  data inside a fold, see the false reports below.
- Not covered: leaks through predictions used as features (stacking, target encoding written by
  hand), `partial_fit`, objects that do not inherit from `BaseEstimator` (or from
  `TransformerMixin` before `enable()`), undersamplers that only drop rows, and leaks that are not
  about fitting at all, such as the same patient or a later time point in training and test (use
  `GroupKFold` or `TimeSeriesSplit`).
- Transformers with randomness and no fixed `random_state` cannot be confirmed stateless by
  re-fitting and are reported if they saw test rows. When a copy cannot be re-fitted, the fit is
  reported.
- Fits made before `enable()` are not recorded, so a leak through them is not reported, and
  foldleak gives no sign that anything was missed.
- Estimators that cross-validate inside their own `fit` are checked only when they do it through
  one of the checked functions on the data as given: `RidgeCV` and `RidgeClassifierCV` with a
  `cv` argument run a `GridSearchCV`, and the finding names them (`RidgeCV.fit`). Not checked:
  `LassoCV`, `ElasticNetCV`, `LarsCV`, `LogisticRegressionCV`, `RFECV`, `CalibratedClassifierCV`,
  `RidgeCV` without `cv` (efficient leave-one-out), and `SequentialFeatureSelector` (it evaluates
  column subsets, which break the lineage).
- Only scikit-learn's own evaluation functions and searches are checked. A hand-written loop
  (`for train, test in KFold(5).split(X): ...`) and a `train_test_split` hold-out are not.
- Rows that a transformer passed through unchanged are tied to its output object. If that output
  is copied or modified outside an instrumented step (`Xi.copy()`, `Xi[mask]`) before it is
  evaluated, only the rows the transformer changed are counted.
- Fits inside folds are only checked when the folds run in the same process (`n_jobs=None` or a
  threading backend), and not in `permutation_test_score`. The main check before the folds always
  runs.
- A fit inside a fold is missed when every test row it saw has an exact copy among the training
  rows and neither the origin nor the order nor the number of its rows gives it away. That takes
  data with few different rows, such as a few yes/no or 3-level features. The
  [table below](#data-with-few-different-rows) gives the rates for:
  - a random part or a bootstrap of the data made without scikit-learn's `resample`, every second
    row copied, and the rows of one class;
  - a few test rows, picked in no order, next to the training rows;
  - a larger array or table whose link to the evaluated rows is lost:
    - `df[features]` after `train.reset_index(drop=True)`, `pd.concat(..., ignore_index=True)` of
      sampled rows or a round trip through a file, unless every row of `df` is different, as with a
      patient number or a continuous outcome. Keeping the index labels avoids this;
    - `df[features].to_numpy()` after `train_test_split(df[features].to_numpy(), ...)` when `df` has
      two or more other columns, or after evaluating `train[features].to_numpy()` when no variable
      holds `train`. Splitting and fitting one array kept in a variable avoids this;
    - an array from which your own code picked the evaluated rows in random order, unless a variable
      holds the row numbers, the mask or a complete `y` in which every value is different;
  - shuffled or sorted data when the test sets are small or few (a single small test set,
    leave-one-out, bootstrap splits, little data), on about 60 rows also a copy in the original
    order; and the data twice, or stacked with other rows, and then shuffled;
  - data that is itself sorted or repeats in a fixed order (a factorial design with its replicates
    in the same order), as a copy, mostly with a single feature or with two copies in a row. The
    array itself and views of it are recognised;
  - a shuffled copy whose gaps were filled.
- A few test rows among other data and training rows are missed: when a fit got rows that are not
  in the evaluated data, test rows without a copy in the training part count only if the fit got
  all of them and there are at least 10, or if the order of the rows shows where they come from.
  After a step of the pipeline that imputed rows with gaps, or in a fold where `fit` changed its
  training rows, a value that such a row can have turned into counts for nothing.
- False reports are possible on data with few different rows, mostly when nearly every test row, but
  not every one, has a copy in the training part. A coincidence of less than 1 in 10,000 is taken as
  proof, and some correct code comes closer to the evaluated data than chance would (rates in the
  second table below, and for 100 rows with `--only correct --rows 100`):
  - a `fit` that uses other data, unless it gets the whole of it from a variable that holds exactly
    these rows and columns. `reference[features]` from a table with more columns, `other[rows]`, and
    data loaded or made inside `fit` were reported in up to 14 of 20 simulated data sets.
    `X_ref = reference[features]` before the evaluation avoids this. A DataFrame that shares no
    index label with the evaluated one is not affected;
  - a `fit` that shuffles or sorts each column of the training rows by itself or puts the columns in
    another order, in up to 13 of 20;
  - a `fit` that clips its training rows and then shuffles them, in up to 1 of 20;
  - other data that repeats the rows of the evaluated data in the same order, such as a second run
    of the same factorial design. The two cannot be told apart.
- foldleak keeps references to the inputs of transformer fits (for re-fitting) and one lineage
  entry per transformed row; `foldleak.clear()` releases them.
- Overhead: `benchmarks/overhead.py` times a grid search over a three-step pipeline (20
  candidates, 5 folds) plus one leaky `cross_val_score`, each run in a fresh process, median of 5
  repeats. Six runs on an Apple M1 (8 cores, 8 GB) with Python 3.13.5, scikit-learn 1.10.0 and
  NumPy 2.5.5 gave these instrumented/plain time ratios: 1.03 to 1.45 for 500 x 50, 0.97 to 1.20
  for 5,000 x 200, and 1.08 to 1.28 for 50,000 x 100 arrays. Other jobs were running (load
  average 4 to 10), so the numbers are noisy; expect roughly 1.0 to 1.5 times the plain run time.
  Models that make many small fits inside each fold cost more: a `BaggingRegressor` of 20 pipelines
  of a scaler and a ridge regression took about 1.5 to 2.2 times the plain run time on 300 to
  20,000 rows of 3 or 5 features (six runs of the same script, load average 3 to 8). Leave-one-out
  and other many-split evaluations of leaky data cost more as well, because every split is
  analysed.
- When an internal step fails (for example an input type it cannot fingerprint), foldleak skips
  that step and emits one `RuntimeWarning` per kind of failure instead of failing silently.
- Warnings that scikit-learn raises inside an instrumented method may point at foldleak's wrapper
  instead of your line.
- The hooks use private scikit-learn functions (`check_cv`, `_fit_and_score`, `_fit_and_predict`
  in `sklearn.model_selection`, and `_safe_indexing`); `enable()` warns if a future version moves
  the first three.

### Data with few different rows

`python benchmarks/repeated_rows.py` simulates models that fit a scaler inside their own `fit` and
counts the evaluations with a finding. Each cell gives the number among 20 data sets of 60 / 300 /
1,000 rows. Values are drawn evenly, `y` holds two classes of equal size, and the evaluation is a
5-fold `cross_val_score` unless the table says otherwise. All of the ways in the first table leak:

| The scaler is fitted on | 1 yes/no | 1 x 3 levels | 2 x 3 levels | 3 x 3 levels | 6 yes/no | 2 x 5 levels | 3 x 10 levels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `X` and other rows | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| `X`, gaps (10%) filled with the median | 19 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| larger array, 75% of it evaluated, taken with `train_test_split` | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| `df[features]`, 75% of `df` evaluated, taken with `df.sample` | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| `X` shuffled | 0 / 16 / 19 | 19 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| `X` sorted | 0 / 16 / 19 | 19 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| `X` shuffled, next to other rows | 0 / 16 / 19 | 19 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| `X` and other rows, shuffled together | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 0 | 20 / 1 / 0 | 20 / 19 / 0 | 20 / 0 / 0 | 20 / 20 / 20 |
| `X` twice, shuffled | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 0 | 20 / 1 / 0 | 20 / 19 / 0 | 20 / 0 / 0 | 20 / 20 / 20 |
| `X` shuffled, after a `SimpleImputer` (5% gaps) | 14 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| `X` shuffled, 2 folds | 0 / 0 / 0 | 0 / 20 / 19 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| `X` shuffled, one test set of 10% | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 19 / 20 | 13 / 20 / 20 | 19 / 20 / 20 | 9 / 20 / 20 | 20 / 20 / 20 |
| `X[order]`, `order` a variable, one test set of 10% | 0 / 20 / 20 | 0 / 20 / 20 | 17 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| `X` shuffled, leave-one-out (at most 300 rows) | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 | 20 / 0 / 0 | 20 / 19 / 19 | 20 / 0 / 0 | 20 / 20 / 20 |
| `X` shuffled, 5 bootstrap training sets | 0 / 0 / 0 | 0 / 0 / 0 | 5 / 0 / 0 | 20 / 2 / 0 | 20 / 20 / 0 | 20 / 0 / 0 | 20 / 20 / 20 |
| `X.copy()`, one test set of 10% | 0 / 20 / 20 | 0 / 20 / 20 | 17 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| `X` and other rows, one test set of 10% | 0 / 20 / 20 | 0 / 20 / 20 | 17 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| training and test rows, one test set of 10% | 0 / 20 / 20 | 0 / 20 / 20 | 17 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| a random half of `X` | 0 / 0 / 0 | 0 / 0 / 0 | 4 / 0 / 0 | 19 / 6 / 1 | 20 / 20 / 20 | 20 / 10 / 1 | 20 / 20 / 20 |
| a random 90% of `X` | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 0 | 20 / 1 / 0 | 20 / 20 / 0 | 20 / 0 / 0 | 20 / 20 / 20 |
| a bootstrap of `X` | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 0 | 20 / 1 / 0 | 20 / 18 / 0 | 20 / 0 / 0 | 20 / 20 / 20 |
| `X[::2].copy()` | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 0 | 20 / 1 / 0 | 20 / 19 / 0 | 20 / 0 / 0 | 20 / 20 / 20 |
| the rows of one class, `X[y == 1]` | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 0 | 20 / 9 / 1 | 20 / 20 / 19 | 20 / 9 / 3 | 20 / 20 / 20 |
| larger array, 75% of it picked at random and evaluated | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 20 / 20 / 0 | 20 / 20 / 20 | 17 / 20 / 0 | 20 / 20 / 20 |
| `df[features]`, `train` from `train_test_split(df)` evaluated after `reset_index` | 0 / 0 / 0 | 0 / 0 / 0 | 5 / 0 / 0 | 20 / 20 / 0 | 20 / 20 / 20 | 16 / 20 / 0 | 20 / 20 / 20 |
| `df[features].to_numpy()`, 75% of it from `train_test_split` evaluated, 3 other columns in `df` | 0 / 0 / 0 | 0 / 0 / 0 | 5 / 0 / 0 | 0 / 1 / 0 | 0 / 4 / 0 | 0 / 1 / 0 | 0 / 20 / 20 |
| training rows and the first 5 test rows | 0 / 0 / 0 | 0 / 0 / 0 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| training rows and 5 test rows picked at random | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 0 | 20 / 1 / 0 | 20 / 6 / 0 | 20 / 0 / 0 | 20 / 20 / 20 |
| `X`, gaps (10%) filled with the median, shuffled | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 4 / 0 / 0 | 0 / 0 / 0 | 5 / 0 / 0 | 7 / 15 / 0 |
| sorted `X`, copied | 0 / 0 / 0 | 0 / 0 / 0 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |
| sorted `X`, twice in a row | 0 / 0 / 0 | 0 / 0 / 0 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 | 20 / 20 / 20 |

Version 0.1.0 reported most of the cells that are low here, and on the same data also correct code
such as a bootstrap of the training rows.

None of the ways in the second table leaks:

| The scaler is fitted on | 1 yes/no | 1 x 3 levels | 2 x 3 levels | 3 x 3 levels | 6 yes/no | 2 x 5 levels | 3 x 10 levels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a bootstrap of the training rows | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| training rows filled up with repeats to the size of `X` | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| training rows, gaps (10%) filled with the median | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| training rows, gaps (10%) filled with 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| training rows clipped at the 10% and 90% quantiles | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| training rows clipped and shuffled | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 |
| other data of the same size, a variable of the script | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| `other[features]`, `other` a table of the same size with the target | 0 / 1 / 1 | 0 / 0 / 0 | 3 / 0 / 0 | 1 / 1 / 0 | 0 / 13 / 0 | 1 / 0 / 0 | 0 / 0 / 0 |
| `other[rows]`, half of a larger array of other data | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 0 | 1 / 1 / 0 | 0 / 14 / 0 | 1 / 0 / 0 | 0 / 0 / 0 |
| other data of the same size, made inside `fit` | 0 / 2 / 0 | 0 / 0 / 0 | 3 / 0 / 0 | 1 / 1 / 0 | 0 / 13 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| training rows, each column shuffled by itself | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 0 | 5 / 1 / 0 | 0 / 13 / 0 | 4 / 0 / 0 | 0 / 0 / 0 |
| training rows, each column sorted by itself | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 / 1 / 0 | 5 / 3 / 0 | 7 / 0 / 0 | 0 / 0 / 0 |
| training rows, columns in reverse order | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 0 | 7 / 0 / 0 | 0 / 13 / 0 | 1 / 0 / 0 | 0 / 0 / 0 |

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
