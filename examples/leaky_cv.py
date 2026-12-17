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
