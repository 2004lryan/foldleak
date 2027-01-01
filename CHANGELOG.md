# Changelog

## 0.1.1 (2027-01-01)

- Fix false `fitted-during-evaluation` findings for correct pipelines on data with repeated rows (survey answers, counts, category codes). Bootstrap copies, oversampled copies, and training rows that were imputed, filled, clipped or rounded, by a step of the pipeline or inside `fit`, and then happen to equal a test row no longer count as test rows seen by the fit, nor do equal rows of other data that `fit` gets whole from a variable. Still falsely reported on some such data: other data that `fit` takes from a larger table (`reference[features]`, `other[rows]`) or loads itself, training rows with their columns rearranged, and now and then training rows clipped and then shuffled. For other data on 300 rows of three 5-level features this is new: 5 of 20 simulated data sets, none with 0.1.0.
- Fits inside a fold are now judged by where their rows come from: the evaluated data or the larger array or table it was taken from (by a slice, a mask, row numbers, `train_test_split`, `shuffle`, `resample` or `DataFrame.sample`), recognised as the same array, a view of it, by index labels, or as a copy in the same row order, also with gaps filled and next to training rows or other data. The data may be kept in an attribute, a dict or a list. The list below names the cases in which this fails.
- Report a fit inside a fold on the evaluated data stacked with other rows, such as `np.vstack([X, U])`. 0.1.0 checked it only when every other row had an equal in the evaluated data.
- `enable(action="raise")` raises `LeakageError` for a fit inside a fold whatever `error_score` is. scikit-learn turned the error into a failed fit and a score of `nan`.
- In exchange, some fits inside a fold that 0.1.0 reported are missed when every test row they saw has an exact copy among the training rows. That takes data with few different rows, such as a few yes/no or 3-level features. Reported less often than by 0.1.0 on such data, with the rates in the README (`benchmarks/repeated_rows.py`):
  - a random part, a bootstrap made without `resample`, every second row copied, or the rows of one class of the evaluated data: rarely reported with up to 9 different rows, and less often the more rows there are;
  - `df[features]` when `train` was evaluated after `train.reset_index(drop=True)`, `pd.concat(..., ignore_index=True)` or a round trip through a file, unless every row of `df` is different: up to about 30 different rows. Keep the index labels to have it reported;
  - `df[features].to_numpy()` after `train_test_split(df[features].to_numpy(), ...)` when `df` has two or more other columns, or after evaluating `train[features].to_numpy()` when no variable holds `train`: also with more different rows;
  - a larger array from which your own code picked the evaluated rows in random order, unless a variable holds the row numbers, the mask or a complete `y` in which every value is different: up to about 30 different rows;
  - shuffled or sorted copies, also next to other rows: with one yes/no feature, and now and then with one 3-level feature on 60 rows; with 2 folds, one small test set, leave-one-out or bootstrap splits also with more features;
  - a copy in the original order, also next to training rows or other data, with one small test set or leave-one-out: up to 9 different rows on 60 rows;
  - the data twice, or stacked with other rows, and then shuffled;
  - a few test rows added to the training rows: with one yes/no or 3-level feature, and with more features when they are in no order;
  - a shuffled copy whose gaps were filled;
  - copies of data whose rows are sorted or repeat in a fixed order: with one feature, and for a factorial design with its replicates in the same order.
- Messages say "saw at least N of the M rows" when exact copies among the training rows leave open whether the fit saw more test rows.
- Fix false findings and wrong row counts on integer, 0/1 and one-hot features. Many different rows of small integers shared a fingerprint (5,000 different rows of 40 binary features had 2,877), so rows a transformer was never fitted on could be reported as seen.

## 0.1.0 (2026-12-18)

- First release: `foldleak.enable()` records the rows every scikit-learn-compatible transformer and resampler is fitted on and traces transformed rows back to their raw rows, then checks every split of `cross_val_score`, `cross_validate`, `cross_val_predict`, `learning_curve`, `validation_curve`, `permutation_test_score` and the search estimators for fits that saw the split's test rows.
- Dense, sparse, pandas and text input; rows a transformer passes through unchanged are tracked by output object, so exploratory copies do not taint the raw data.
- Findings as `LeakageWarning`, `LeakageError` (`action="raise"`) or `foldleak.report()`, each with a suggested pipeline rewrite.
- `foldleak.preprocessing.MSC` and `SNV` for spectral data.
