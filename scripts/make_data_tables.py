"""Data description tables for the report (BUILD_LOG step 25). Nothing here touches a model or a result.

Writes tables/data_sources.csv, descriptive_merged.csv, descriptive_returns_forward_vol.csv, asset_coverage.csv and
test_set_data_facts.csv. Run from the project root: python scripts/make_data_tables.py"""
import datetime as dt
import sys
from pathlib import Path

sys.path.append(".")
import numpy as np
import pandas as pd

from src.data import FRED_SERIES, FX_BASKET, GPR_URL, IMPLIED_VOL, INDICES, PAIRS, PROCESSED_DIR, RAW_DIR, load_pair
from src.features import price_features
from src.validation import forward_vol

TAB = Path("tables")
TAB.mkdir(exist_ok=True)
H = 10
mtime = lambda path: dt.date.fromtimestamp(Path(path).stat().st_mtime).isoformat()

df = pd.read_parquet(PROCESSED_DIR / "merged.parquet")
test_start = df.index.searchsorted(pd.Timestamp("2024-01-01"))

# ------------------------------------------------------------------ data_sources.csv
rows = []


def add(series, provider, code, freq, path, note=""):
    d = pd.read_parquet(path)
    s = d["close"] if "close" in d else d.iloc[:, 0]
    s = s.dropna()
    rows.append({"series": series, "provider": provider, "ticker / code": code, "frequency": freq, "pulled (file written)": mtime(path),
                 "rows": len(s), "first": s.index[0].date().isoformat(), "last": s.index[-1].date().isoformat(), "file": str(path), "note": note})


add("USD/NOK OHLC (merged table, Part 1)", "Yahoo Finance", "NOK=X", "daily", RAW_DIR / "usdnok.parquet", "7 bad rows dropped by src.data.clean_usdnok -> 4,345 rows in merged.parquet")
for name, ticker in FX_BASKET.items():
    add(f"{name} close (merged table)", "Yahoo Finance", ticker, "daily", RAW_DIR / f"{name.lower()}.parquet", "used for the earlier feature search only")
labels = {"brent": "Brent crude, USD per barrel", "vix": "CBOE VIX", "ovx": "CBOE crude oil volatility index (OVX)", "vxv": "CBOE 3-month VIX (VXV)",
          "epu": "US Economic Policy Uncertainty (daily)", "t10y2y": "US 10Y-2Y yield spread", "fedfunds": "US Fed Funds rate"}
for col, code in FRED_SERIES.items():
    add(labels[col], "FRED (St. Louis Fed)", code, "monthly" if col == "fedfunds" else "daily", RAW_DIR / f"{col}.parquet")
add("Daily Geopolitical Risk index (GPR)", "Caldara and Iacoviello (public download)", "data_gpr_daily_recent.xls", "daily", RAW_DIR / "gpr.parquet", GPR_URL)
add("USD/NOK noon buying rate (long history, step 16 only)", "FRED (Federal Reserve)", "DEXNOUS", "daily", RAW_DIR / "dexnous.parquet")
for name in ["USDNOK", *PAIRS, *INDICES]:
    ticker = "NOK=X" if name == "USDNOK" else {**PAIRS, **INDICES}[name]
    add(f"{name} daily OHLC (Part 2)", "Yahoo Finance", ticker, "daily", RAW_DIR / "pairs" / f"{name.lower()}.parquet", "raw file before cleaning")
for name, series_id in IMPLIED_VOL.items():
    add(f"{'VIX' if name == 'SP500' else 'VXN'} (implied volatility, benchmark for {name})", "FRED (St. Louis Fed)", series_id, "daily",
        RAW_DIR / "pairs" / f"{series_id.lower()}.parquet")
ev_ = pd.read_csv("data/events.csv", parse_dates=["date"])
rows.append({"series": "Scheduled FOMC, CPI and payrolls dates", "provider": "Federal Reserve meeting calendars; BLS release archives",
             "ticker / code": "data/events.csv", "frequency": "event dates", "pulled (file written)": mtime("data/events.csv"), "rows": len(ev_),
             "first": ev_.date.min().date().isoformat(), "last": ev_.date.max().date().isoformat(), "file": "data/events.csv",
             "note": "{} FOMC, {} CPI, {} payrolls; includes scheduled dates after the data end".format(*[int((ev_.event == k).sum()) for k in ("fomc", "cpi", "payrolls")])})
pd.DataFrame(rows).to_csv(TAB / "data_sources.csv", index=False)

# ------------------------------------------------------------------ descriptive statistics, all 16 columns of the merged table
fwd = forward_vol(df["usdnok_close"], H)
logret = np.log(df["usdnok_close"]).diff()
samples = {"full sample 2010-2026": df.index >= df.index[0], "through 2023 (before the locked test set)": df.index < df.index[test_start]}
desc = []
for label, mask in samples.items():
    for col in df.columns:
        s = df.loc[mask, col]
        desc.append({"sample": label, "variable": col, "count": s.notna().sum(), "mean": s.mean(), "std": s.std(), "min": s.min(),
                     "median": s.median(), "max": s.max(), "first": s.dropna().index[0].date(), "last": s.dropna().index[-1].date()})
pd.DataFrame(desc).to_csv(TAB / "descriptive_merged.csv", index=False, float_format="%.6g")
print("merged table:", df.shape, df.index[0].date(), "to", df.index[-1].date(), "| columns:", list(df.columns))

ret_rows = []
for label, mask in samples.items():
    r, f = logret[mask].dropna(), fwd[mask].dropna()
    ret_rows.append({"sample": label, "series": "USD/NOK daily log return", "count": len(r), "mean": r.mean(), "std": r.std(), "skewness": r.skew(),
                     "excess kurtosis": r.kurt(), "min": r.min(), "median": r.median(), "max": r.max(), "annualised std": r.std() * np.sqrt(252)})
    ret_rows.append({"sample": label, "series": "forward 10-day volatility (annualised)", "count": len(f), "mean": f.mean(), "std": f.std(),
                     "skewness": f.skew(), "excess kurtosis": f.kurt(), "min": f.min(), "median": f.median(), "max": f.max()})
pd.DataFrame(ret_rows).to_csv(TAB / "descriptive_returns_forward_vol.csv", index=False, float_format="%.6g")

# ------------------------------------------------------------------ coverage of every series used in Part 2 (after cleaning, partial last day dropped)
cov = []
for name in ["USDNOK", *PAIRS, *INDICES]:
    raw = pd.read_parquet(RAW_DIR / "pairs" / f"{name.lower()}.parquet")
    s = load_pair(name)["close"]
    if s.index[-1] == pd.Timestamp.today().normalize():
        s = s.iloc[:-1]
    cov.append({"series": name, "rows used": len(s), "first": s.index[0].date(), "last": s.index[-1].date(), "raw rows": len(raw),
                "bad rows dropped": len(raw) - len(load_pair(name)), "pulled": mtime(RAW_DIR / "pairs" / f"{name.lower()}.parquet")})
for name, series_id in IMPLIED_VOL.items():
    s = pd.read_parquet(RAW_DIR / "pairs" / f"{series_id.lower()}.parquet")["level"].dropna()
    cov.append({"series": "VIX" if name == "SP500" else "VXN", "rows used": len(s), "first": s.index[0].date(), "last": s.index[-1].date(),
                "raw rows": len(s), "bad rows dropped": 0, "pulled": mtime(RAW_DIR / "pairs" / f"{series_id.lower()}.parquet")})
pd.DataFrame(cov).to_csv(TAB / "asset_coverage.csv", index=False)

# ------------------------------------------------------------------ the data the single test-set read uses (merged.parquet, USD/NOK)
X = price_features(df["usdnok_close"])
train = np.arange(0, test_start - H)
cutoff = fwd.iloc[train].quantile(0.80)
y = (fwd >= cutoff).astype(float).where(fwd.notna())
lab = np.arange(test_start, len(df))
labelled = X.iloc[lab].notna().all(axis=1).values & y.iloc[lab].notna().values
facts = {"merged.parquet rows": len(df), "merged first": df.index[0].date(), "merged last": df.index[-1].date(),
         "test rows (from 2024-01-01)": len(lab), "test rows without a label (last 10 days)": int((~y.iloc[lab].notna()).sum()),
         "labelled test rows": int(labelled.sum()), "first labelled": df.index[lab][labelled][0].date(), "last labelled": df.index[lab][labelled][-1].date(),
         "label cutoff (training rows before 2024)": cutoff, "high-volatility days": int(y.iloc[lab][labelled].sum()),
         "base rate": y.iloc[lab][labelled].mean(), "training rows (t+10 before 2024)": len(train)}
pd.Series(facts).to_frame("value").to_csv(TAB / "test_set_data_facts.csv")
print(pd.Series(facts).to_string())
