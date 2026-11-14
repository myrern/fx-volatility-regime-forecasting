# FX Volatility Regime Forecasting

Predicting whether USD/NOK enters a **high-volatility regime** over the next 10 trading days, using only information available at the close of day *t*, and testing whether the same model works on other currency pairs and on equity indices.

Semester project for **MST0052 Predictive Modelling with Machine Learning**, BI Norwegian Business School (Fall 2026). It is a learning exercise, not a production system and not investment advice: the model forecasts the *size* of future moves, not their direction.

## Problem

For each trading day *t*, forward realized volatility over the next *H* = 10 days is

```
σ(t+1→t+H) = sqrt( (252 / H) · Σ r²(t+i) ),   r(t+i) = ln( S(t+i) / S(t+i-1) )
```

The label is `y_t = 1` if σ is at or above the 80th percentile of forward volatility **in the training rows** (recomputed in every fold, never from future data). A false alarm costs 1 and a missed regime costs *r* = 3 (sensitivity 1 to 10), so the model alerts when its probability is at least 1/(1+r) = 0.25.

## Result in short

- **Final model:** logistic regression (L2, C = 1) on four volatility features of the price series (5-day and 20-day realized volatility, their ratio, 5-day return), log-transformed and standardised. Chosen before the model search.
- **Four model families** (logistic regression, random forest, SVM, gradient boosting) tuned as in the course lectures, on two feature sets (price only; price + OVX + scheduled US events), compared on the same purged walk-forward folds. A pre-declared adoption rule decided whether anything replaces the logistic regression; **none did**.
- **Validation:** expanding-window walk-forward folds, validation years 2012–2023, 10-day purge, seven scored years; PR-AUC, Brier score and expected cost with a 60-day block bootstrap. The test set (2024 onward) was read once.
- **Other assets:** the same fixed model refitted on seven currency pairs and two equity indices, plus an implied-volatility benchmark (VIX, VXN) for the indices, and a 2014–2015 oil-shock stress test of the frozen model.

Full results are collected in `notebooks/05_final.ipynb`; every decision and its reasoning is in `BUILD_LOG.md`.

## Repository layout

```
src/            importable code
  data.py         downloads and cleans the data (Yahoo Finance, FRED), builds the merged USD/NOK file
  features.py     price, OVX and scheduled-event features (computed from information at the close of day t)
  validation.py   forward volatility, purged walk-forward folds, out-of-fold predictions
  models.py       model factories: logistic, random forest, SVM (Platt-calibrated), boosting (chronological early stopping)
  evaluation.py   PR-AUC, expected cost, block bootstrap, one-standard-error rule, adoption rule
  stress_test.py  frozen-model run through the 2014-2015 oil collapse
notebooks/
  01_exploration.ipynb      first look at the data and target
  02_feature_search.ipynb   earlier feature and model search that led to the locked model
  03_models.ipynb           Part 1: the four model families, tuned one at a time
  04_pairs.ipynb            Part 2: other currency pairs and equity indices
  05_final.ipynb            final model and all report numbers, read from tables/ and figures/
  06_stress_test.ipynb      2014-2015 oil-shock stress test
  07_vix_benchmark.ipynb    equity indices against VIX / VXN
scripts/
  make_report_assets.py   regenerates every figure (figures/) and table (tables/, results_summary.json)
  read_test_set.py        the single read of the locked test set (refuses to run twice)
tests/            unit tests for the leakage properties (purge, labels, features, per-fold cutoffs)
data/events.csv   scheduled FOMC / CPI / payrolls dates; raw and processed data are not committed
figures/, tables/ generated outputs used in the report
BUILD_LOG.md      step-by-step log: what was built, why, results, and the plan written before each run
CHANGELOG.md      status, decisions and dated changes
```

## Reproducing the results

Python 3.11+ (developed on 3.14). Dependencies are pinned in `requirements.txt`; all random seeds are 42.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data                           # download raw data and build data/processed/merged.parquet
python -m pytest -q tests                    # leakage unit tests
jupyter nbconvert --to notebook --execute --inplace notebooks/03_models.ipynb   # about an hour
jupyter nbconvert --to notebook --execute --inplace notebooks/04_pairs.ipynb notebooks/06_stress_test.ipynb notebooks/07_vix_benchmark.ipynb
python scripts/make_report_assets.py         # figures/ and tables/
python scripts/read_test_set.py --confirm    # once only
jupyter nbconvert --to notebook --execute --inplace notebooks/05_final.ipynb
```

Data come from Yahoo Finance and FRED and can be revised after the dates listed in `tables/data_sources.csv`, so a fresh pull can differ slightly from the numbers in the report.

## Data

Every series is public and third-party.

| Series | Provider | Ticker / code |
|---|---|---|
| USD/NOK, EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF, USDSEK daily OHLC | Yahoo Finance | `NOK=X`, `EURUSD=X`, `GBPUSD=X`, `JPY=X`, `AUDUSD=X`, `CAD=X`, `CHF=X`, `SEK=X` |
| S&P 500, Nasdaq Composite daily OHLC | Yahoo Finance | `^GSPC`, `^IXIC` |
| OVX (crude oil implied volatility) | FRED | `OVXCLS` |
| VIX, VXN (equity implied volatility) | FRED | `VIXCLS`, `VXNCLS` |
| Brent crude (stress-test chart only) | FRED | `DCOILBRENTEU` |
| FOMC, CPI, payrolls dates | public calendars | `data/events.csv` |

## Limitations

- Only classical machine learning, as required by the course (no deep learning).
- Few scored years: seven for USD/NOK and 4 to 9 for the other assets, so fold-to-fold variability is large and most differences between models are not statistically distinguishable.
- The other pairs share the USD and the same crises, and the two equity indices overlap heavily, so they are not independent confirmations.
- The headline cost ratio r = 3 was chosen after seeing the 2014–2023 validation results; the implied-volatility benchmark was added after seeing the equity-index result. Both are logged as such in `BUILD_LOG.md`.
- Tree models cannot predict above the range seen in training (visible in 2020); the calm 2024–2026 test period has few high-volatility days (28 of 696), so test-set estimates are very wide.
