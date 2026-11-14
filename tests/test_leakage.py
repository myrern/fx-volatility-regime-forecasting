"""Unit tests for the leakage properties of the validation scheme and the features (run: python -m pytest -q tests)."""
import sys

sys.path.append(".")
import numpy as np
import pandas as pd

from src.features import PRICE_FEATURES, price_features
from src.models import ChronologicalBoosting, logistic_model
from src.validation import forward_vol, purged_folds, walk_forward_oof

H = 10


def synthetic_close(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.006, n))), index=idx)


def test_training_labels_never_reach_the_validation_year():
    close = synthetic_close()
    test_start = close.index.searchsorted(pd.Timestamp("2014-01-01"))
    folds = list(purged_folds(close.index, range(2011, 2014), H, test_start))
    assert folds
    for _, train, val in folds:
        assert train[-1] + H < val[0]                      # the label at the last training day ends before validation
        assert val[-1] < test_start - H + 1                # validation never touches the locked test set
        assert set(train).isdisjoint(val)


def test_forward_vol_uses_only_the_next_h_days():
    close = synthetic_close()
    full = forward_vol(close, H)
    t = 800
    expected = np.sqrt(252 / H * (np.log(close).diff().iloc[t + 1:t + H + 1] ** 2).sum())
    assert abs(full.iloc[t] - expected) < 1e-12
    cut = forward_vol(close.iloc[:t + H + 1], H)           # data after t+H removed: same value at t
    assert abs(cut.iloc[t] - full.iloc[t]) < 1e-12
    assert np.isnan(full.iloc[-1])                         # the last H days have no label


def test_price_features_do_not_look_ahead():
    close = synthetic_close()
    full = price_features(close)
    for t in (300, 900, 1400):
        cut = price_features(close.iloc[:t + 1])
        assert (cut.iloc[-1] - full.iloc[t]).abs().max() < 1e-12


def test_label_cutoff_comes_from_training_rows_only():
    """Changing the data after the training window must not change the predictions in that fold."""
    close = synthetic_close()
    X, fwd = price_features(close)[PRICE_FEATURES], forward_vol(close, H)
    test_start = close.index.searchsorted(pd.Timestamp("2014-01-01"))
    folds = list(purged_folds(close.index, [2012], H, test_start))
    base = walk_forward_oof(X, lambda: logistic_model(PRICE_FEATURES), fwd, folds, X["vol_20d"])
    _, train, val = folds[0]
    fwd2 = fwd.copy()
    fwd2.iloc[val[0]:] = fwd2.iloc[val[0]:] * 5            # alter the future (validation year and later)
    changed = walk_forward_oof(X, lambda: logistic_model(PRICE_FEATURES), fwd2, folds, X["vol_20d"])
    assert np.allclose(base["p"].values, changed["p"].values)


def test_chronological_early_stopping_keeps_order():
    close = synthetic_close(1200)
    X, fwd = price_features(close)[PRICE_FEATURES].dropna(), forward_vol(close, H)
    y = (fwd.loc[X.index] >= fwd.quantile(0.8)).astype(float).fillna(0)
    model = ChronologicalBoosting(learning_rate=0.1, max_depth=2, max_iter=200).fit(X.iloc[:600], y.iloc[:600])
    assert 1 <= model.n_iter_ <= 200
    assert model.predict_proba(X.iloc[600:700]).shape == (100, 2)
