"""Frozen-model run through the 2014-2015 oil collapse without retraining (BUILD_LOG step 22).

Train once on rows whose label ends before `train_end`, freeze the label cutoff, then predict every day of the stress
window. Used by notebooks/06_stress_test.ipynb and scripts/make_report_assets.py."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import evaluation as ev
from .features import PRICE_FEATURES
from .models import boosting_model, logistic_model, random_forest_model


def stress_test(close, X, fwd, horizon=10, r=ev.HEADLINE_R, train_end="2014-06-01", start="2014-06-02", end="2015-12-31"):
    """Fit the final models once on data before `train_end` and predict the window [start, end].

    close: price series; X: price features; fwd: forward volatility (see validation.forward_vol).
    Returns a namespace with the window rows, frozen label cutoff, predictions `prob`, alerts `alert` (probability
    models at p >= 1/(1+r), persistence at the cutoff tuned on the training rows), and the fitted `models`."""
    n_train = close.index.searchsorted(pd.Timestamp(train_end))
    train = np.arange(0, n_train - horizon)                      # the label at t looks `horizon` days ahead
    cutoff = fwd.iloc[train].quantile(0.80)                      # frozen for the whole window
    y_all = (fwd >= cutoff).astype(float).where(fwd.notna())
    window = (close.index >= start) & (close.index <= end) & fwd.notna().values
    X = X[PRICE_FEATURES]
    X_w, y_w = X[window], y_all[window]

    usable = X.iloc[train].notna().all(axis=1) & y_all.iloc[train].notna()
    X_tr, y_tr = X.iloc[train][usable], y_all.iloc[train][usable]
    models = {
        "logistic": logistic_model(PRICE_FEATURES, C=1.0),
        "forest": random_forest_model(min_samples_leaf=50, max_features=4),
        "boosting": boosting_model(learning_rate=0.1, max_depth=3),
    }
    prob = pd.DataFrame({name: m.fit(X_tr, y_tr).predict_proba(X_w)[:, 1] for name, m in models.items()}, index=X_w.index)

    pers_cut = ev.best_cutoff(y_tr.values, X_tr["vol_20d"].values, r)
    alert = prob >= 1 / (1 + r)
    alert["persistence"] = (X_w["vol_20d"] >= pers_cut).values
    return SimpleNamespace(train=train, usable=usable, cutoff=cutoff, window=window, X_w=X_w, y_w=y_w, y_tr=y_tr, X_tr=X_tr,
                           models=models, prob=prob, alert=alert, pers_cut=pers_cut)
