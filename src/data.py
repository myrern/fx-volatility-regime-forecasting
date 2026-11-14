"""End-to-end data pull from Yahoo Finance and FRED, merged into one daily DataFrame.

All series are public and third-party. FRED series are read from the public
fredgraph CSV endpoint, so no API key is needed.

Run `python -m src.data` to download raw files to data/raw/ and write the merged
frame to data/processed/merged.parquet.
"""
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

START = "2010-01-01"
FRED_LEAD_IN = "2009-10-01"  # earlier FRED start so lags and forward-fill are populated on day one

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# Yahoo Finance: USD/NOK OHLC plus the G10 basket used for PCA.
USDNOK = "NOK=X"
FX_BASKET = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "USDSEK": "SEK=X",
}

# FRED: column name -> series id.
FRED_SERIES = {
    "brent": "DCOILBRENTEU",
    "vix": "VIXCLS",
    "ovx": "OVXCLS",  # CBOE crude oil implied volatility (starts 2007)
    "vxv": "VXVCLS",  # CBOE 3-month S&P 500 implied volatility (starts 2007)
    "epu": "USEPUINDXD",  # US Economic Policy Uncertainty, daily, newspaper-based
    "t10y2y": "T10Y2Y",
    "fedfunds": "FEDFUNDS",
}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# Long USD/NOK history for the robustness check: Federal Reserve noon New York
# buying rate, daily from 1971. Kept as its own raw file, not merged onto the
# Yahoo calendar.
LONG_HISTORY = {"dexnous": "DEXNOUS"}
LONG_HISTORY_START = "1971-01-01"

# Daily Geopolitical Risk index (Caldara and Iacoviello), newspaper-based.
GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"


def pull_yahoo(ticker: str, start: str = START) -> pd.DataFrame:
    """Daily OHLC for one Yahoo ticker, columns flattened to open/high/low/close."""
    df = yf.download(ticker, start=start, progress=False, auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"Yahoo returned no data for {ticker}")
    df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    df.index = pd.to_datetime(df.index).rename("date")
    return df


def pull_fred(series_id: str, start: str = START) -> pd.Series:
    """One FRED series as floats; FRED marks missing values with '.'."""
    resp = requests.get(FRED_URL, params={"id": series_id, "cosd": start}, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text), index_col=0, parse_dates=True, na_values=".")
    s = df.iloc[:, 0].astype(float)
    s.index = s.index.rename("date")
    return s.rename(series_id)


# Market-implied volatility for the equity indices (step 26): FRED series, cached under data/raw/pairs/.
IMPLIED_VOL = {"SP500": "VIXCLS", "NASDAQ": "VXNCLS"}


def load_implied_vol(index_name: str, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Implied-volatility index for an equity index, on that index's trading days. Forward-filled across holidays
    only: the value on day t is the index closing level of day t (or the last earlier one), never a later one."""
    series_id = IMPLIED_VOL[index_name]
    path = RAW_DIR / "pairs" / f"{series_id.lower()}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pull_fred(series_id, "2009-10-01").to_frame("level").to_parquet(path)
    s = pd.read_parquet(path)["level"].dropna()
    return s.reindex(s.index.union(trading_days)).ffill().reindex(trading_days).rename("vix_level")


def pull_gpr() -> pd.Series:
    """Daily GPR index (calendar days) from the authors' public .xls file."""
    resp = requests.get(GPR_URL, timeout=60)
    resp.raise_for_status()
    df = pd.read_excel(BytesIO(resp.content), usecols=["date", "GPRD"])
    s = df.dropna().set_index("date")["GPRD"].astype(float)
    s.index = pd.to_datetime(s.index).rename("date")
    return s.rename("gpr")


def download_raw(start: str = START) -> None:
    """Download every series and save it under data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    pull_yahoo(USDNOK, start).to_parquet(RAW_DIR / "usdnok.parquet")
    for name, ticker in FX_BASKET.items():
        pull_yahoo(ticker, start)[["close"]].to_parquet(RAW_DIR / f"{name.lower()}.parquet")
    for name, series_id in FRED_SERIES.items():
        pull_fred(series_id, min(start, FRED_LEAD_IN)).to_frame(name).to_parquet(RAW_DIR / f"{name}.parquet")
    for name, series_id in LONG_HISTORY.items():
        pull_fred(series_id, LONG_HISTORY_START).dropna().to_frame(name).to_parquet(RAW_DIR / f"{name}.parquet")
    gpr = pull_gpr()
    gpr[gpr.index >= min(start, FRED_LEAD_IN)].to_frame().to_parquet(RAW_DIR / "gpr.parquet")


# Part 2 (notebook 04): the currency pairs the final model is tested on. USD/NOK itself is the reference.
PAIRS = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "CAD=X",
    "USDCHF": "CHF=X",
    "USDSEK": "SEK=X",
}


# Equity indices (step 23): a different asset class for the same model.
INDICES = {"SP500": "^GSPC", "NASDAQ": "^IXIC"}


def load_pair(name: str) -> pd.DataFrame:
    """Daily OHLC for one test pair, one equity index or 'USDNOK', pulled from Yahoo once and cached under
    data/raw/pairs/. FX gets the same bad-tick cleaning as USD/NOK. For an index only a close outside the
    day's high-low range is dropped: the FX spike rule would delete real crash and rebound days (March 2020)."""
    path = RAW_DIR / "pairs" / f"{name.lower()}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        ticker = USDNOK if name == "USDNOK" else {**PAIRS, **INDICES}[name]
        pull_yahoo(ticker).to_parquet(path)
    raw = pd.read_parquet(path)
    if name in INDICES:
        outside = np.maximum(np.log(raw["close"] / raw["high"]), np.log(raw["low"] / raw["close"])) > 0.005
        clean, dropped = raw[~outside], raw.index[outside]
    else:
        clean, dropped = clean_usdnok(raw)
    print(f"{name}: dropped {len(dropped)} bad rows {[d.date().isoformat() for d in dropped]}")
    return clean


def clean_usdnok(fx: pd.DataFrame) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Drop rows where Yahoo's USD/NOK bar is a bad tick; return (clean, dropped dates).

    Yahoo's NOK=X has isolated corrupt closes (e.g. 2020-03-20 close 7.74 vs
    ~11.5, 2021-12-27 close 8.00 vs ~8.8) that would inject fake volatility
    into both the target and the features. A row is dropped if
    - close lies outside [low, high] by more than 0.5% (log), or
    - the close moves >3% and the next day reverses more than half of it.
    This is one-off cleaning of historical raw data, not a feature computed
    at time t, so using the next day for the spike test does not leak into
    any model input.
    """
    c = fx["close"]
    outside = np.maximum(np.log(c / fx["high"]), np.log(fx["low"] / c)) > 0.005
    r = np.log(c).diff()
    spike = (r.abs() > 0.03) & ((r + r.shift(-1)).abs() < 0.5 * r.abs())
    bad = outside | spike
    return fx[~bad], fx.index[bad]


def build_merged() -> pd.DataFrame:
    """Merge raw files onto the USD/NOK trading calendar.

    No look-ahead:
    - FRED daily series (Brent, VIX, OVX, 3-month VIX, 10Y-2Y) are
      forward-filled only, so a holiday gap carries the last known value
      forward, never a future one.
    - The newspaper indices (EPU, GPR) are compiled after the papers come
      out, so each value is moved one calendar day later before the
      forward-fill: the value for day d is first used on day d+1.
    - FEDFUNDS is a monthly average dated the 1st of the month, and is not
      known until the month has ended. It is shifted so month M's value first
      appears on the first day of month M+1.
    """
    fx, dropped = clean_usdnok(pd.read_parquet(RAW_DIR / "usdnok.parquet"))
    print(f"Dropped {len(dropped)} bad USD/NOK rows: {[d.date().isoformat() for d in dropped]}")
    df = fx.add_prefix("usdnok_")

    for name in FX_BASKET:
        close = pd.read_parquet(RAW_DIR / f"{name.lower()}.parquet")["close"]
        df[name.lower()] = close.reindex(df.index).ffill()

    for name in ("brent", "vix", "ovx", "vxv", "t10y2y"):
        s = pd.read_parquet(RAW_DIR / f"{name}.parquet")[name]
        df[name] = s.reindex(df.index.union(s.index)).ffill().reindex(df.index)

    for name in ("epu", "gpr"):
        s = pd.read_parquet(RAW_DIR / f"{name}.parquet")[name]
        s.index = s.index + pd.Timedelta(days=1)  # published the day after
        df[name] = s.reindex(df.index.union(s.index)).ffill().reindex(df.index)

    ff = pd.read_parquet(RAW_DIR / "fedfunds.parquet")["fedfunds"]
    ff.index = ff.index + pd.offsets.MonthBegin(1)  # known only after month end
    df["fedfunds"] = ff.reindex(df.index.union(ff.index)).ffill().reindex(df.index)

    return df.sort_index()


def main() -> None:
    download_raw()
    df = build_merged()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_DIR / "merged.parquet")
    print(f"{df.shape[0]} rows, {df.index.min().date()} to {df.index.max().date()}")
    print("Missing values per column:")
    print(df.isna().sum().to_string())


if __name__ == "__main__":
    main()
