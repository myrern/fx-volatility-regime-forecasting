# Changelog

Running log of significant changes and decisions. Newest entry first. Read the status block before starting work.

## Current status

- **State (2026-11-12):** all modelling steps are done and logged in `BUILD_LOG.md`. Final model: logistic regression (price volatility features, C = 1, alert at p >= 0.25, headline cost ratio r = 3). Part 1 (four model families, two feature sets), Part 2 (other currency pairs and equity indices, implied-volatility benchmark), stress test and the single test-set read are complete.
- **Report assets:** `python scripts/make_report_assets.py` regenerates every figure (`figures/`, PNG) and table (`tables/`, CSV and `results_summary.json`); `notebooks/05_final.ipynb` collects them. The test set was read once (`scripts/read_test_set.py`, refuses to run twice).
- **Notebooks:** `03_models` (Part 1), `04_pairs` (pairs and indices), `05_final` (final results), `06_stress_test`, `07_vix_benchmark`; `02` is the earlier feature search.
- **Next:** write the report (PDF due 2026-11-20 12:00); oral exam 2026-12-14/15. Nothing after the initial commits is committed yet.

## Open items

- Commit and push the work since the second commit (needs the author's go-ahead).
- Report wording: no model beat the logistic regression under the pre-declared rule; the stress test does not test tree extrapolation (2014-15 stays inside the training range); the pairs and indices have only 4 to 9 scored years each; the implied-volatility benchmark was added after seeing the index result.

## Decisions

| Decision | Choice |
|---|---|
| Forward horizon H | 10 trading days |
| Regime threshold | 80th percentile of the training rows of each fold (recomputed per fold) |
| Sample start | 2010-01-01 |
| Validation | purged expanding walk-forward, yearly folds 2012-2023, 10-day purge; a year is scored only with at least 10 high-volatility days (seven scored years); test set from 2024-01-01 |
| Headline cost ratio r = C_FN / C_FP | 3 (chosen after seeing the 2014-2023 validation results); r = 1, 2, 4, 5, 10 shown as sensitivity; alert at p >= 1/(1+r) |
| Model adoption | a model replaces the locked logistic regression only if it passes the three-part rule fixed in `BUILD_LOG.md` step 20; none did |
| Optional extension source (MOVE / COT / HY OAS) | not used |

## Log

### 2026-11-12: finishing steps
- Models: random forest, SVM (balanced class weights + Platt scaling), gradient boosting (chronological early stopping) added in `src/models.py` and tuned as in the lectures; two feature sets (price only; price + OVX + scheduled FOMC/CPI/payrolls dates). No arm adopted.
- Other assets (`src/data.py: load_pair, load_implied_vol`): EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF, USDSEK, S&P 500, Nasdaq Composite; VIX and VXN from FRED as benchmarks for the indices.
- Stress test (2014-15 oil shock), single test-set read, report assets script, leakage unit tests (`tests/test_leakage.py`, 5 passing), `requirements.txt` extended (scipy, nbformat).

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
