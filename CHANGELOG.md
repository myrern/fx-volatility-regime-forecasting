# Changelog

Running log of significant changes and decisions. Newest entry first. Read the status block before starting work.

## Current status

- **State:** data pull works end to end (`python -m src.data`). Feature engineering, CV splitter, models and evaluation are docstring-only stubs.
- **Next step:** exploratory notebook (series plots, realized-vol distribution, positive-class share for H=10 and H=20), then `features.py` and the purged walk-forward splitter with its leakage test.
- **Not yet committed:** everything after the initial commit (scaffold, data pull, this file).

## Open items

- Last row (today's date at pull time) may be a partial trading day; drop it or use closed days only before modelling.
- USD/SEK has one flagged spike on 2020-03-19 (feeds the PCA basket only); not cleaned yet.
- Cost-ratio choice (r) is still to be justified with evidence from CV, not asserted.
- pandas 3.x / numpy 2.x are pinned; revisit if the course expects older versions.

## Decisions

| Decision | Choice |
|---|---|
| Forward horizon H | 10 trading days primary; 20 as a comparison run (change one thing at a time, same validation protocol) |
| Regime threshold | 80th percentile of the training sample |
| Sample start | 2010-01-01 |
| Optional extension source (MOVE / COT / HY OAS) | Postponed |
| Cost ratio r = C_FN / C_FP | Sweep r = 1, 3, 5 during threshold tuning on CV; theoretical threshold 1/(1+r) holds only if probabilities are calibrated |

## Log

### Data pull and cleaning
- `src/data.py`: pulls USD/NOK OHLC and the G10 basket (EUR, GBP, JPY, SEK) from Yahoo Finance; Brent, VIX, 10Y-2Y and Fed Funds from FRED via the public CSV endpoint (no API key). Writes `data/raw/*.parquet` and `data/processed/merged.parquet` (4,345 rows, 2010-01-01 onward, no missing values).
- No look-ahead in the merge: Brent, VIX and 10Y-2Y are forward-filled only; Fed Funds (monthly) is shifted so month M first appears on the first day of month M+1.
- Yahoo's USD/NOK has corrupt closes (e.g. 2020-03-20 close 7.74 vs ~11.5). `clean_usdnok` drops rows where the close is outside [low, high] by more than 0.5%, or moves more than 3% and is more than half reversed the next day. Dropped 7 rows: 2010-07-01, 2019-01-01, 2020-01-01, 2020-03-20, 2021-01-01, 2021-12-27, 2022-07-11.
- Added `pyarrow` and `requests` to `requirements.txt`.

### Project scaffold
- Folders `data/raw`, `data/processed`, `notebooks`, `src`, `tests`, `app`; docstring-only modules `data`, `features`, `validation`, `models`, `evaluation`, `stress_test`; `tests/test_leakage.py`; pinned `requirements.txt`.
- Streamlit dashboard planned for `app/` after the model is locked; write `src/` as importable functions so the app is cheap to add.

### Repository setup
- Private GitHub repo `fx-volatility-regime-forecasting`, branch `main`, remote `origin` set. Initial commit contains `README.md` and `.gitignore`. Nothing pushed yet.
- README explains this is a course project (MST0052, BI Norwegian Business School) with stated limitations.
- Working rule: no commit or push without asking first.
