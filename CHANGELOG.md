# Changelog

## Unreleased

- Fix false `fitted-during-evaluation` findings for correct pipelines on data with repeated rows (survey answers, counts, category codes). Bootstrap copies, oversampled copies, and training rows that were imputed, filled, clipped or rounded, by a step of the pipeline or inside `fit`, and then happen to equal a test row no longer count as test rows seen by the fit, nor do equal rows of a separate data set that is a variable of the script.
- Fits inside a fold are now judged by where their rows come from: the evaluated data or the larger array or table it was taken from (by a slice, a mask, row numbers, `train_test_split`, `shuffle`, `resample` or `DataFrame.sample`), recognised as the same array, a view of it, by index labels, or as a copy in the same row order, also with gaps filled and next to training rows or other data. The table may hold more columns, such as the target or an identifier, and may be kept in an attribute, a dict or a list.
- Report a fit inside a fold on the evaluated data stacked with other rows, such as `np.vstack([X, U])`. It was not checked at all.
- `enable(action="raise")` raises `LeakageError` for a fit inside a fold whatever `error_score` is. scikit-learn turned the error into a failed fit and a score of `nan`.
- In exchange, some fits inside a fold that 0.1.0 reported are missed when every test row they saw has an exact copy among the training rows. That takes data with few different rows, such as a few yes/no or 3-level features. Reported less often than by 0.1.0 on such data, with the rates in the README (`benchmarks/repeated_rows.py`):
  - a random part, a bootstrap made without `resample`, every second row copied, or the rows of one class of the evaluated data: rarely reported with up to 9 different rows, and less often the more rows there are;
  - a larger array from which your own code picked the evaluated rows in random order, when no row numbers, mask, remaining rows, index labels, identifier, target column or `y` that differs from row to row show it: up to about 30 different rows;
  - shuffled or sorted copies, also next to other rows: with one yes/no feature, and now and then with one 3-level feature on 60 rows; with 2 folds, one small test set, leave-one-out or bootstrap splits also with more features;
  - a copy in the original order, also next to training rows or other data, with one small test set or leave-one-out: up to 9 different rows on 60 rows;
  - the data twice in random order;
  - a few test rows added to the training rows: with one yes/no or 3-level feature;
  - a shuffled copy whose gaps were filled;
  - copies of data whose rows are sorted or repeat in a fixed order: with one feature, and for a factorial design with its replicates in the same order.
- Messages say "saw at least N of the M rows" when exact copies among the training rows leave open whether the fit saw more test rows.
- Fix false findings and wrong row counts on integer, 0/1 and one-hot features. Many different rows of small integers shared a fingerprint (5,000 different rows of 40 binary features had 2,877), so rows a transformer was never fitted on could be reported as seen.

## 0.1.0 (2026-12-18)

- First release: `foldleak.enable()` records the rows every scikit-learn-compatible transformer and resampler is fitted on and traces transformed rows back to their raw rows, then checks every split of `cross_val_score`, `cross_validate`, `cross_val_predict`, `learning_curve`, `validation_curve`, `permutation_test_score` and the search estimators for fits that saw the split's test rows.
- Dense, sparse, pandas and text input; rows a transformer passes through unchanged are tracked by output object, so exploratory copies do not taint the raw data.
- Findings as `LeakageWarning`, `LeakageError` (`action="raise"`) or `foldleak.report()`, each with a suggested pipeline rewrite.
- `foldleak.preprocessing.MSC` and `SNV` for spectral data.
