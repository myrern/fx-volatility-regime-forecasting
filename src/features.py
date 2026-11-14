"""Feature construction. Every feature at day t uses only information known at the close of day t."""
import numpy as np
import pandas as pd

PRICE_FEATURES = ["vol_5d", "vol_20d", "vol_ratio", "ret_5d"]
OVX_FEATURES = ["ovx_level", "ovx_rel_60d"]
EVENT_FEATURES = ["fomc_in_window", "cpi_in_window", "payrolls_in_window"]


def price_features(close):
    """Volatility features from the USD/NOK close: 5- and 20-day realized vol, their ratio, 5-day return."""
    r = np.log(close).diff()
    X = pd.DataFrame(index=close.index)
    X["vol_5d"] = np.sqrt(252 * (r**2).rolling(5).mean())
    X["vol_20d"] = np.sqrt(252 * (r**2).rolling(20).mean())
    X["vol_ratio"] = X["vol_5d"] / X["vol_20d"]
    X["ret_5d"] = r.rolling(5).sum()
    return X


def ovx_features(ovx):
    """Oil implied volatility (OVX): the level, and the level relative to its own 60-day average."""
    V = pd.DataFrame(index=ovx.index)
    V["ovx_level"] = ovx
    V["ovx_rel_60d"] = ovx / ovx.rolling(60).mean()
    return V


def event_features(index, events, horizon):
    """1 if a scheduled FOMC / CPI / payrolls date falls within the next `horizon` business days.

    The dates are published in advance, so the flags are known at the close of day t.
    """
    E = pd.DataFrame(index=index)
    window_end = index + pd.offsets.BDay(horizon)
    for kind in ["fomc", "cpi", "payrolls"]:
        dates = np.sort(events.loc[events.event == kind, "date"].values)
        first_after = np.searchsorted(dates, index.values, side="right")   # first event strictly after t
        next_event = pd.DatetimeIndex(np.append(dates, np.datetime64("NaT", "ns"))[first_after])
        E[f"{kind}_in_window"] = (next_event <= window_end).astype(float)
    return E
