"""Purged expanding-window walk-forward validation."""
import numpy as np
import pandas as pd


def forward_vol(close, horizon):
    """Annualised realized volatility over the next `horizon` trading days (the target before thresholding)."""
    r = np.log(close).diff()
    return np.sqrt(252 / horizon * (r**2).rolling(horizon).sum().shift(-horizon))


def purged_folds(index, years, horizon, test_start):
    """Yield (year, train_rows, validation_rows). Training stops `horizon` rows before the validation year,
    because the label at day t looks `horizon` days ahead. Nothing from `test_start` onward is ever used."""
    for yr in years:
        val_start = index.searchsorted(pd.Timestamp(f"{yr}-01-01"))
        val_end = min(index.searchsorted(pd.Timestamp(f"{yr + 1}-01-01")), test_start - horizon)
        train_rows = np.arange(0, val_start - horizon)
        val_rows = np.arange(val_start, val_end)
        assert train_rows[-1] + horizon < val_rows[0], "training labels reach into the validation year"
        yield yr, train_rows, val_rows


def walk_forward_oof(X, make_model, fwd_vol, folds, persistence, quantile=0.80):
    """Out-of-fold probabilities. In every fold the high-volatility cutoff is the `quantile` of forward
    volatility in that fold's training rows only, and the model is refitted from scratch."""
    parts = []
    for yr, train_rows, val_rows in folds:
        cutoff = fwd_vol.iloc[train_rows].quantile(quantile)
        y = (fwd_vol >= cutoff).astype(float).where(fwd_vol.notna())
        usable = X.iloc[train_rows].notna().all(axis=1) & y.iloc[train_rows].notna()
        model = make_model().fit(X.iloc[train_rows][usable], y.iloc[train_rows][usable])
        parts.append(pd.DataFrame({"year": yr, "y": y.iloc[val_rows].values,
                                   "p": model.predict_proba(X.iloc[val_rows])[:, 1],
                                   "persistence": persistence.iloc[val_rows].values},
                                  index=X.index[val_rows]))
    return pd.concat(parts)
