# Changelog

## Unreleased

- Fix false `fitted-during-evaluation` findings for correct pipelines on data with repeated rows (survey answers, counts, category codes). Bootstrap copies, oversampled copies and imputed training rows that happen to equal a test row no longer count as test rows seen by the fit, nor do equal rows of a separate data set that is a variable of the script.
- Fits inside a fold are now judged by where their rows come from: the evaluated data or the larger array it was taken from (by a slice, a mask, row numbers, `train_test_split`, `shuffle` or `resample`), recognised as the same array, a view of it, or a copy in the same row order, also next to training rows or other data.
- Report a fit inside a fold on the evaluated data stacked with other rows, such as `np.vstack([X, U])`. It was not checked at all.
- In exchange, some fits inside a fold that 0.1.0 reported are missed when every test row they saw has an exact copy among the training rows. Still reported: a fit on the evaluated data or on the larger array it was taken from, whole, as a slice, or joined to the training rows. No longer reported on such data: a fit on a random part or a bootstrap of the data made without `resample`; a fit on a larger array when the evaluated rows were picked from it in random order and neither row numbers, labels nor the remaining rows show it; and, with a single feature of 2 or 3 values, some shuffled or incomplete copies. The README's Limitations give the details.
- Messages say "saw at least N of the M rows" when exact copies among the training rows leave open whether the fit saw more test rows.
- Fix false findings and wrong row counts on integer, 0/1 and one-hot features. Many different rows of small integers shared a fingerprint (5,000 different rows of 40 binary features had 2,877), so rows a transformer was never fitted on could be reported as seen.

## 0.1.0 (2026-12-18)

- First release: `foldleak.enable()` records the rows every scikit-learn-compatible transformer and resampler is fitted on and traces transformed rows back to their raw rows, then checks every split of `cross_val_score`, `cross_validate`, `cross_val_predict`, `learning_curve`, `validation_curve`, `permutation_test_score` and the search estimators for fits that saw the split's test rows.
- Dense, sparse, pandas and text input; rows a transformer passes through unchanged are tracked by output object, so exploratory copies do not taint the raw data.
- Findings as `LeakageWarning`, `LeakageError` (`action="raise"`) or `foldleak.report()`, each with a suggested pipeline rewrite.
- `foldleak.preprocessing.MSC` and `SNV` for spectral data.
