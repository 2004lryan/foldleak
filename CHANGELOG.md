# Changelog

## Unreleased

- Fix false `fitted-during-evaluation` findings for correct pipelines on data with repeated rows (survey answers, counts, category codes). Bootstrap copies, oversampled copies and imputed training rows that happen to equal a test row no longer count as test rows seen by the fit.
- In exchange, a fit inside a fold that peeks at the test rows is reported less often than in 0.1.0 when every test row has an exact copy among the training rows. Still reported: a fit on exactly the evaluated data, and a fit on more rows than the training part whose row counts repeated training rows cannot explain, such as `X[:-1]` or the training rows plus `X` on data with enough different rows. No longer reported on such data: a fit on no more rows than the training part has, on a bootstrap of the whole data, on two copies of it, on the whole data with too many rows left out or too few different rows, and on test rows after a step of the same pipeline has imputed or resampled rows. The README's Limitations give examples.
- Messages say "saw at least N of the M rows" when exact copies among the training rows leave open whether the fit saw more test rows.
- Fix false findings and wrong row counts on integer, 0/1 and one-hot features. Many different rows of small integers shared a fingerprint (5,000 different rows of 40 binary features had 2,877), so rows a transformer was never fitted on could be reported as seen.

## 0.1.0 (2026-12-18)

- First release: `foldleak.enable()` records the rows every scikit-learn-compatible transformer and resampler is fitted on and traces transformed rows back to their raw rows, then checks every split of `cross_val_score`, `cross_validate`, `cross_val_predict`, `learning_curve`, `validation_curve`, `permutation_test_score` and the search estimators for fits that saw the split's test rows.
- Dense, sparse, pandas and text input; rows a transformer passes through unchanged are tracked by output object, so exploratory copies do not taint the raw data.
- Findings as `LeakageWarning`, `LeakageError` (`action="raise"`) or `foldleak.report()`, each with a suggested pipeline rewrite.
- `foldleak.preprocessing.MSC` and `SNV` for spectral data.
