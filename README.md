# FX Volatility Regime Forecasting

Predicting whether USD/NOK enters a **high-volatility regime** over the next 10–20 trading days, using only information available at the close of day *t*.

> **Status:** early setup. Data pipeline, models and results are not yet implemented.

## About this project

This is a semester project for **MST0052 Predictive Modelling with Machine Learning** at BI Norwegian Business School (Fall 2026). It is a learning exercise, not a production system, and it has deliberate limitations:

- **Course scope:** only classical machine learning is used (regularized logistic regression, SVM, random forests, gradient boosting, PCA). No deep learning.
- **Public data only:** every series comes from free, third-party sources (Yahoo Finance, FRED), so data quality, revisions and history are limited to what those sources provide.
- **One currency pair, one sample:** results are for USD/NOK over a single historical window and may not generalize to other pairs or future regimes.
- **Regime shifts:** models trained on past data can degrade in unprecedented shocks; the 2014–2015 oil-collapse stress test examines this.
- **No trading claims:** the model forecasts volatility, not direction. Any trading-strategy extension is exploratory, and backtests ignore transaction costs and slippage unless stated otherwise.
- **Not investment advice.**

## Motivation

FX returns are close to a random walk, but volatility clusters: large moves tend to follow large moves (Engle's ARCH/GARCH work). Forecasting the *dispersion* of future returns is therefore a better-grounded target than forecasting their direction.

This project predicts **volatility regimes, not price direction**. It is not a directional trading signal.

## Problem

For each trading day *t*, compute the forward realized volatility over the next *H* trading days:

```
σ(t+1→t+H) = sqrt( (252 / H) · Σ r²(t+i) ),   r(t+i) = ln( S(t+i) / S(t+i-1) )
```

The binary label is `y_t = 1` if σ exceeds the 80th percentile of the **training sample** (never computed using future data), else `0`. This gives a realistic ~20% positive class.

## Data

All series come from public, third-party aggregators.

| Series | Provider | Ticker / Code |
|---|---|---|
| USD/NOK daily OHLC | Yahoo Finance | `NOK=X` |
| G10 FX basket (for PCA) | Yahoo Finance | `EURUSD=X`, `GBPUSD=X`, `JPY=X`, `SEK=X` |
| Brent crude oil | FRED | `DCOILBRENTEU` |
| CBOE VIX | FRED | `VIXCLS` |
| US 10Y–2Y yield spread | FRED | `T10Y2Y` |
| US Fed Funds rate | FRED | `FEDFUNDS` |

## Features

All features use only information known at the close of day *t*.

- **USD/NOK dynamics:** 5d/20d realized volatility, volatility acceleration ratio, Parkinson high-low estimator, normalized 14d ATR, 5d/20d cumulative log returns
- **Energy spillover:** Brent 5d/20d momentum, Brent 20d realized volatility, 30d rolling Brent–USD/NOK correlation
- **Global macro risk:** VIX level and 5d change, US 10Y–2Y slope, Fed Funds level
- **Multi-currency factors:** two principal components of G10 basket returns, fit on training data only

## Models

A baseline ladder, all compared under the same validation rule:

1. **Naive:** majority-class predictor and a volatility-persistence heuristic
2. **Linear:** standardized logistic regression (L2 and L1)
3. **Nonlinear:** SVM (RBF), random forest, gradient boosting

No deep learning is used.

## Validation

Expanding-window **purged walk-forward cross-validation**, with a purge gap equal to the horizon *H* between each training fold and its validation fold, because the label at *t* looks ahead to *t+H*. Scalers, imputers and PCA are fit inside each training fold only. A final held-out test block is evaluated exactly once, after all models and hyperparameters are locked.

## Evaluation

- Primary: PR-AUC and F1 for the high-volatility class
- Calibration: Brier score
- Decision threshold tuned on training CV data, with an explicit asymmetric cost argument (a missed regime shift is costlier than a false alarm)

## Planned extensions

- **Stress test:** freeze a pipeline trained on pre-June-2014 data and run it through the 2014–2015 oil collapse without retraining
- **Robustness:** at most one additional data source (MOVE index, CFTC positioning, or high-yield OAS)
- **Applications:** turn the regime forecast into a usable product, for example volatility-aware position sizing or hedging rules, and backtest trading strategies built on it

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Repository layout

```
data/raw/         # downloaded data (git-ignored)
data/processed/   # merged, feature-ready dataset (git-ignored)
notebooks/        # exploration and analysis
src/
  data.py         # Yahoo Finance and FRED pull
  features.py     # feature engineering
  validation.py   # purged walk-forward CV splitter
  models.py       # pipelines and baseline ladder
  evaluation.py   # metrics, threshold tuning, calibration
  stress_test.py  # 2014-2015 oil-shock run
tests/
  test_leakage.py # leakage tests for the CV splitter
app/              # Streamlit dashboard (added once the model is locked)
```

## Disclaimer

This is an academic project for educational purposes. It is not investment advice.
