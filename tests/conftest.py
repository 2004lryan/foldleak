import numpy as np
import pytest

import foldleak


@pytest.fixture
def leak():
    """foldleak enabled in record mode, with a clean store; disabled afterwards."""
    foldleak.clear()
    foldleak.enable(action="record")
    try:
        yield foldleak
    finally:
        foldleak.disable()
        foldleak.clear()


@pytest.fixture
def regression():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 8)) * [1, 2, 3, 4, 5, 6, 7, 8] + 3
    y = X @ rng.normal(size=8) + rng.normal(size=60)
    return X, y


@pytest.fixture
def classification():
    from sklearn.datasets import make_classification

    return make_classification(n_samples=80, n_features=30, n_informative=4, random_state=0)


@pytest.fixture
def spectra():
    """Synthetic NIR-like spectra with multiplicative and additive scatter."""
    rng = np.random.default_rng(1)
    wl = np.linspace(0, 1, 50)
    conc = rng.uniform(0, 1, size=40)
    pure = np.exp(-((wl - 0.4) ** 2) / 0.01) + 0.5 * np.exp(-((wl - 0.7) ** 2) / 0.02)
    base = 1 + 0.2 * wl
    a = rng.normal(0, 0.1, size=(40, 1))
    b = rng.uniform(0.8, 1.2, size=(40, 1))
    X = a + b * (base + conc[:, None] * pure) + rng.normal(0, 0.002, size=(40, 50))
    return X, conc
