# Changelog

## 0.1.0 (2026-12-18)

- First release: `foldleak.enable()` records the rows every scikit-learn-compatible transformer and resampler is fitted on and traces transformed rows back to their raw rows, then checks every split of `cross_val_score`, `cross_validate`, `cross_val_predict`, `learning_curve`, `validation_curve`, `permutation_test_score` and the search estimators for fits that saw the split's test rows.
- Dense, sparse, pandas and text input; rows a transformer passes through unchanged are tracked by output object, so exploratory copies do not taint the raw data.
- Findings as `LeakageWarning`, `LeakageError` (`action="raise"`) or `foldleak.report()`, each with a suggested pipeline rewrite.
- `foldleak.preprocessing.MSC` and `SNV` for spectral data.
