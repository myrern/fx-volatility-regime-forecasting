# Build log: what we built, why, and what to be able to explain

Step-by-step record of the first modelling pipeline in `notebooks/02_feature_search.ipynb` (logistic regression on the 10-day volatility regime). Each step lists what was built, why, the things to be able to explain, and its status. `CHANGELOG.md` tracks project-level changes and decisions; this file tracks understanding.

**Status legend:** Done = code run in the notebook and results match. Given = code provided, waiting for the notebook run. Planned = not started.

## Progress

| Step | What | Status |
|---|---|---|
| 1 | Log returns and forward 10-day realized volatility | Done |
| 2 | Chronological train / val / test split with purge gaps | Done |
| 3 | Training-only 80th-percentile threshold and binary label `y` | Done |
| 4 | First features (5d vol, 20d vol, ratio, 5d return), checked for look-ahead | Done |
| 5 | Baselines: majority class and volatility persistence; confusion matrix, precision, recall, F1, PR-AUC | Done |
| 6 | Logistic regression pipeline (scaler + classifier); read coefficients | Done |
| 7 | Probabilities, threshold movement, precision vs recall, cost argument | Done |
| 8 | Purged walk-forward CV instead of one split; mean and std across folds | Done |
| 9 | Tune `C`; validation curve (U-curve) and learning curve | Done |
| 10 | k-NN, naive Bayes, SVM, `PolynomialFeatures`: compare and explain why / why not | Done: none beats logistic |
| 11 | Add remaining feature groups one at a time (Brent, VIX/macro, PCA) | Done (closed after pre-declared final round): no group passes; OVX level is the only candidate variant |
| 13 | Lock the model; cost-based alert threshold (cutoffs chosen on earlier years) | Done: theory cutoff beats persistence at every r; headline r = 4 |
| 14 | Amendment round: HAR regression, GARCH(1,1), scheduled events | Done: none adopted; model locked for good |
| 15 | Block-bootstrap interval for the cost saving | Done: positive at every r, not significant at r = 4 |
| 16 | Robustness: 23 validation years (FRED series), more training history, 2008 | Done: tie holds over 23 years; more training history does not help |
| 17 | Horizon sensitivity: H = 5, 10, 15, 21 | Done: ranking tie and lower cost at every horizon; H = 10 kept |
| 18 | Confirmation test for scheduled events on 1999-2013 | Done: not confirmed (gain +0.006, cost equal); locked model stays |
| 19 | Ablation (calibrated persistence) and label-cutoff sensitivity | Done: 1-feature logistic as cheap as locked model; conclusion holds at 75th and 85th percentile |
| 20 | Final report phase, Part 1: tune locked logistic, random forest, SVM, gradient boosting; price-only vs price + OVX + events; headline r = 3 | Done: all four models; no arm adopted, the locked logistic stays |
| 21 | Final report phase, Part 2: final model refit on other currency pairs (`04_pairs.ipynb`) | Done |
| 22 | Stress test, 2014-2015 oil shock (`06_stress_test.ipynb`) | Done |
| 23 | Equity indices S&P 500 and Nasdaq (section 4 of `04_pairs.ipynb`) | Done |
| 24 | Single test-set read, locked logistic at r = 3 | Planned; nothing run on 2024 onward |
| 25 | Report assets script (`scripts/make_report_assets.py`) | Done, rerun after final changes |
| 26 | Implied-volatility benchmark for the indices (`07_vix_benchmark.ipynb`) | Done |

## Fixed settings so far

- Horizon H = 10 trading days (H = 20 is a later comparison run).
- Regime threshold: 80th percentile of the training sample.
- Sample: 2010-01-01 onward, 4,345 daily rows after cleaning.
- Splits (provisional): train 2010 to 2018, validation 2019 to 2023, test from 2024-01-01. The test block is not touched until the end.

## Open issues to test later

### Test block has few high-volatility days
- **Problem:** with the 2010 to 2018 training threshold (0.1374), the 2024 to 2026 test block has only 33 positive days out of 696 (4.7%). Test PR-AUC and F1 will be noisy, and one extra spike could swing them. Validation (2019 to 2023) is the opposite: 30.4% positive.
- **Options to compare once the model is built:**
  1. Keep the split as is and report that the test block is low-volatility, with careful wording on conclusions.
  2. Move the test start earlier (e.g. 2022) so it includes a stress period. Risk: choosing the boundary after seeing the labels is mild snooping, which the report would have to disclose.
  3. Re-threshold on an expanding or rolling window instead of the fixed training percentile. More realistic for live use, but changes the target definition, so treat it as a robustness check.
- **How to decide:** walk-forward CV (step 8) gives many more evaluation folds than one test block. Compare model rankings and scores under each option, and pick based on stability, not on which looks best.
- **Status:** open, revisit after step 8.

### Walk-forward folds with very few high-volatility days
- **Problem:** with yearly validation folds, 2017 and 2019 have 0 positives and 2018 has 1, so PR-AUC is undefined or meaningless there. Fold scores vary enormously (std about the same size as the mean) because volatility regimes cluster in time.
- **Current handling (step 8):** score a fold only if it has at least 10 positives (7 of 10 folds), and also report pooled out-of-fold PR-AUC. The cutoff of 10 is a judgment call.
- **Options to compare later:** (1) 2-year folds, (2) fewer, longer folds, (3) pooled out-of-fold metrics only, (4) rolling-origin blocks sized by positive count. Check which gives stable model rankings.
- **Status:** open, revisit when comparing the nonlinear models.

### Fixed (training-percentile) label vs rolling-lookback label
- **Question:** the high-volatility days cluster, with long calm stretches that have almost no positives (2017 to 2019). Should the label use a rolling lookback percentile (e.g. the 80th percentile of the last 1 to 2 years) so it adapts to the current market?
- **Two different targets:** fixed/expanding threshold = "is volatility high in absolute terms?" (what a hedger cares about). Rolling threshold = "is volatility high compared with its recent norm?" (a volatility shift, a harder question). Long calm periods with no positives are real under the first definition; the model should say "no" there. The problem there is evaluation (PR-AUC undefined), not the label.
- **Exploratory check (not the CV, quick scratch run, 2014 to 2023, threshold from already-observed forward volatility, shifted by H):**

| Label | Share of positives by year (2017 / 2018 / 2019 / 2021) | Pooled share | Persistence PR-AUC |
|---|---|---|---|
| Fixed (2010 to 2018 percentile) | 0.00 / 0.01 / 0.00 / 0.15 | 0.220 | 0.588 |
| Rolling 252 days | 0.05 / 0.23 / 0.08 / 0.07 | 0.195 | 0.369 |
| Rolling 504 days | 0.03 / 0.16 / 0.08 / 0.09 | 0.221 | 0.528 |
| Rolling 1008 days | 0.00 / 0.05 / 0.01 / 0.29 | 0.244 | 0.599 |

- **Reading:** shorter lookbacks spread positives a little more evenly across calm years, but the share still swings (from 0.03 to 0.58 by year for 504 days). The persistence rule gets much worse with a short lookback, because the target stops being "vol is high" and becomes "vol rose above its recent level". PR-AUC across different label definitions is not directly comparable, since each is a different task with a different base rate.
- **Current decision:** keep the expanding-training percentile (already recomputed per fold, so it drifts slowly: 0.133 to 0.151) as the headline label. The current market is already used through the features.
- **To test later (after step 11):** a rolling-lookback label (candidate 504 days) as a documented robustness comparison, with a pre-stated criterion (stability of model ranking across folds, not the best-looking score). Also consider extra features that describe the current regime, e.g. vol_20d relative to a 1-year average.
- **Status:** open.

---

## Step 1: Log returns and forward realized volatility

**What we built**
- `logret = np.log(close).diff()`: daily log return, looks backward, known at the close of day t.
- `fwd_vol = np.sqrt(252 / H * (logret**2).rolling(H).sum().shift(-H))`: annualized realized volatility over the *next* H days, looks forward. This is the target quantity, not a feature.

**Why**
- The project predicts the dispersion of future returns, so we first need a measurable definition of "future volatility".
- Log returns are additive over time, symmetric (a 8 to 10 move and a 10 to 8 move are +/- the same), independent of the price level, and the standard input to realized variance. For small daily moves they are almost the same as simple returns.

**Verified (scratch run)**
- 4,345 rows; exactly 10 NaN values, the last 10 rows; last valid date 2026-09-07.
- Median about 10.1%, mean about 10.8% annualized; max about 61% (March 2020).
- Hand recomputation of one day matches the vectorized value exactly.

**Be able to explain**
1. Why the last H rows have no target, and why we drop them and never fill them.
2. That the value on day t uses returns from t+1 onward, so it is a target and must never be used as a feature.
3. What `.shift(-H)` does and why an off-by-one error here would leak silently.
4. Why the square root of 252 (daily variance to annualized volatility).
5. Why log returns and not price levels or simple returns.

---

## Step 2: Chronological split with purge gaps

**What we built**
- Date boundaries `2019-01-01` (validation start) and `2024-01-01` (test start), converted to row positions with `searchsorted`.
- `train_idx = [0, val_start - H)`, `val_idx = [val_start, test_start - H)`, `test_idx = [test_start, end]`.
- An assertion that the label window of the last training row (position + H) ends before validation starts, and the same for validation and test.

**Why**
- A random split would put training rows after validation rows in time and leak the future.
- The label at day t depends on returns up to t+H, so training rows near the boundary have labels built from validation-period returns. Stopping H rows early (the purge) removes that overlap.

**Verified (scratch run)**

| Block | Rows | Dates | NaN targets |
|---|---|---|---|
| train | 2,332 | 2010-01-01 to 2018-12-17 | 0 |
| val | 1,287 | 2019-01-02 to 2023-12-15 | 0 |
| test | 706 | 2024-01-01 to 2026-09-21 | 10 |

- Purged rows: 2018-12-18 to 2018-12-31 and 2023-12-18 to 2023-12-29.
- The test block is about 2.7 years; use `2024-09-21` instead for exactly 2 years.

**Be able to explain**
1. Why the split is chronological, not random, and what the purge protects against.
2. Why validation and test each get their own purge.
3. Why the test block stays untouched until the very end.
4. A known weakness: validation (2019 to 2023) contains COVID and 2022, while training (2010 to 2018) contains no comparable shock. Step 3 shows how this shifts the class balance.

---

## Step 3: Training-only threshold and the binary label

**What we built**
- `thr = fwd_vol.iloc[train_idx].quantile(0.80)`: the 80th percentile of forward vol, computed on the training block only.
- `y = (fwd_vol >= thr)`, with NaN kept where `fwd_vol` is NaN (the last H rows), so those rows can be dropped explicitly.
- The same `thr` labels train, validation and test. Validation and test are never used to set it.

**Why**
- The threshold is learned from data, like a scaler's mean. Computing it on the full sample would let the future decide what counts as "high volatility" (leakage).
- Using one fixed threshold means "high vol" has the same meaning in every block, so distribution shifts show up as different class shares.

**Verified (scratch run)**
- Train threshold: 0.1374 annualized (full-sample would be 0.1380, so the leak would be tiny here, but the principle stands).

| Block | Valid rows | Positives | Share |
|---|---|---|---|
| train | 2,332 | 467 | 20.0% |
| val | 1,287 | 391 | 30.4% |
| test | 696 | 33 | 4.7% |

- Share by year swings from 0% (2017, 2019) to 63% (2022). The regimes cluster in time.

**Be able to explain**
1. Why the threshold comes from training data only, and why the same threshold is applied to validation and test.
2. Why the class share is 20% in train by construction but 30% in validation: the 2020 and 2022 shocks have no counterpart in 2010 to 2018.
3. Why the test block has only 33 positives: calm 2024 to 2026 volatility sits mostly below a threshold set on 2010 to 2018.
4. What that means for evaluation: test PR-AUC and F1 will be very noisy with 33 positives. Open decision: whether to move the test boundary (see chat notes).

---

## Step 4: First features, checked for look-ahead

**What we built**
- A function `make_features(close)` that returns four features per day, each using only returns up to and including day t:
  - `vol_5d` = sqrt(252 * mean(r^2) over the last 5 days)
  - `vol_20d` = same over 20 days
  - `vol_ratio` = `vol_5d / vol_20d` (is volatility accelerating?)
  - `ret_5d` = sum of the last 5 daily log returns (5-day move)
- A truncation test: recompute the features from data cut at day t and compare with the full-data value for day t.

**Why**
- Volatility clusters, so recent realized volatility is the natural first predictor of future volatility.
- The feature volatility uses the same definition as the target (root of mean squared returns, not demeaned standard deviation), so they are directly comparable.
- Features must be knowable at the close of day t. The truncation test proves it empirically instead of by reasoning.

**Verified (scratch run)**
- NaN counts: `vol_5d` 5, `vol_20d` 20, `vol_ratio` 20, `ret_5d` 5. First row with all features: 2010-01-29.
- Truncation test: maximum difference 0.0, so no look-ahead.
- Correlation with forward vol: `vol_20d` 0.47, `vol_5d` 0.38, `ret_5d` 0.13.

**Be able to explain**
1. Why `rolling(5)` on day t uses days t-4 to t, so no shift is needed, while the target needed `.shift(-H)`.
2. Why the first rows are NaN (not enough history) and how the imputer and row dropping handle this later.
3. What the truncation test proves, and why it is stronger than reading the code.
4. Why recent vol predicts future vol (clustering), and why the 20-day window is a better predictor than the noisier 5-day window.
5. Why `ret_5d` has a positive correlation with volatility here (big USD/NOK up-moves, NOK weakness, tend to come with high vol) even though the model is not meant to predict direction.

---

## Step 5: Baselines and evaluation metrics

**What we built**
- Training and validation sets: `X_train`, `y_train` (rows with NaN features dropped, 2,312 rows left) and `X_val`, `y_val` (1,287 rows). The test block is not used.
- Baseline 1, `DummyClassifier(strategy="most_frequent")`: always predicts the majority class (calm).
- Baseline 2, volatility persistence: predict "high" when `vol_20d` is at or above its own 80th percentile in the training block (0.1382). Meaning: if volatility is high now, it stays high.
- Metrics on validation: confusion matrix, precision, recall and F1 for the positive class, and PR-AUC (`average_precision_score`).

**Why**
- Lecture 3 and 5: always know the baseline. Every later model must beat it, otherwise its complexity isn't justified.
- With 20 to 30% positives, accuracy is misleading: a model that never flags anything looks good on it.
- The persistence rule is the smart-naive benchmark. If logistic regression barely beats it, the extra features add little.

**Verified (scratch run, validation block)**

| Baseline | Accuracy | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| Dummy (majority) | 0.696 | 0.000 | 0.000 | 0.000 | 0.304 |
| Persistence (`vol_20d`) | 0.765 | 0.623 | 0.570 | 0.595 | 0.654 |

- Dummy confusion matrix: [[896, 0], [391, 0]]. It catches no high-volatility day.
- Persistence confusion matrix: [[761, 135], [168, 223]].
- PR-AUC of a model with no skill equals the positive share, here 0.304. This is the floor.
- The persistence PR-AUC uses `vol_20d` as a continuous score, while its F1 uses a hard 80th-percentile cutoff.

**Be able to explain**
1. Why the dummy gets 69.6% accuracy and is still useless (precision, recall and F1 are zero for the class we care about).
2. The confusion matrix layout in scikit-learn: [[TN, FP], [FN, TP]].
3. Precision (of my alarms, how many were real) and recall (of the real spikes, how many did I catch), and F1 as their harmonic mean.
4. Why PR-AUC is preferred to ROC-AUC for imbalanced data, and why its no-skill floor is the positive share, not 0.5.
5. Why the persistence rule works (volatility clustering) and why it's the bar logistic regression must clear.
6. Why we compare at the class level (positive class) and not the overall averages.

---

## Step 6: First logistic regression

**What we built**
- `make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))`, fit on the training block only, scored on validation.
- A second fit with `class_weight=None` for comparison.
- Coefficient reading: sign gives direction, size gives relative importance, since all features are standardized.

**Why**
- Lecture 5: logistic regression is the first model for any binary problem. It is transparent, fast and gives probabilities.
- Scaling is needed because the features have very different units (`ret_5d` around 0.015, `vol_ratio` around 0.3), and the penalty treats every coefficient equally. The scaler sits inside the pipeline so it is fitted on training data only.
- `class_weight="balanced"` makes mistakes on the rare high-volatility class cost more, so the model doesn't just predict "calm".

**Verified (scratch run, validation block)**

| Model | PR-AUC | F1 | Precision | Recall | Brier | Flagged share |
|---|---|---|---|---|---|---|
| Dummy | 0.304 | 0.000 | 0.000 | 0.000 | | 0% |
| Persistence | 0.654 | 0.595 | 0.623 | 0.570 | | |
| Logistic, balanced | 0.652 | 0.622 | 0.517 | 0.780 | 0.197 | 45.8% |
| Logistic, no weights | 0.654 | 0.426 | 0.684 | 0.309 | 0.163 | 13.8% |

- Confusion matrix (balanced): [[611, 285], [86, 305]]. Without weights: [[840, 56], [270, 121]].
- Standardized coefficients (balanced): `vol_5d` 0.50, `vol_20d` 0.99, `vol_ratio` -0.41, `ret_5d` 0.02. Intercept -0.40.
- Brier score of always predicting the training share: 0.222.

**Findings**
- Logistic regression with these 4 features does not beat the persistence rule on PR-AUC (0.652 vs 0.654). The ranking quality is the same: both mostly use current volatility. This is an honest result and the reason to add more features (step 11).
- Weighting changes the threshold behavior, not the ranking: PR-AUC is almost identical, but F1, precision and recall move a lot.
- The Brier score of the balanced model is worse partly because class weights distort the probabilities (mean predicted probability 0.49 vs true share 0.30). The unweighted model is better calibrated.

**Be able to explain**
1. The sigmoid: score to probability, and why 0.5 is the default cutoff.
2. A coefficient as a change in log-odds per one standard deviation of the feature.
3. Why `vol_ratio` is negative: for a given `vol_20d`, a high recent/long-term ratio means vol is a short spike, which mean-reverts.
4. What `class_weight="balanced"` does and why recall goes up while precision falls.
5. Why PR-AUC barely changes with weights (it depends only on the ranking of probabilities).
6. Why logistic regression is not clearly better than persistence yet, and what we do about it.

---

## Step 7: Decision threshold and the cost argument

**What we built**
- Predicted probabilities from the unweighted logistic regression (better calibrated than the balanced one).
- A precision-recall curve on validation, and a table of what happens at different cutoffs.
- The cost-based cutoff from decision theory: with cost ratio r = C_FN / C_FP, flag a day when P(high vol) >= 1 / (1 + r). For r = 1, 3, 5 that is 0.50, 0.25, 0.167.
- Total cost curves, cost = FP + r * FN, and a calibration table (mean predicted probability vs actual frequency per bin).

**Why**
- The model outputs a probability; the 0.5 cutoff is a default, not a law. Missing a volatility spike (unhedged) costs more than a false alarm (a hedge that expires worthless), so the cutoff should move down.
- The 1 / (1 + r) rule is only valid if the probabilities are calibrated, which is why we check calibration.
- Important: this step is for understanding the trade-off on validation. The cutoff used in the final results must be chosen on out-of-fold predictions from training data (step 8), never on validation or test.

**Verified (scratch run, validation block, unweighted model)**

| r | Cutoff | Flagged | Precision | Recall | F1 | FP | FN | Cost (FP + r*FN) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.500 | 13.8% | 0.684 | 0.309 | 0.426 | 56 | 270 | 326 |
| 3 | 0.250 | 37.0% | 0.578 | 0.703 | 0.634 | 201 | 116 | 549 |
| 5 | 0.167 | 56.6% | 0.457 | 0.852 | 0.595 | 395 | 58 | 685 |

- Best-F1 cutoff on validation: 0.248 (F1 0.636, precision 0.576, recall 0.711), close to the r = 3 cost cutoff.
- Cost-minimizing cutoff found on validation vs theory: r = 1: 0.29 vs 0.50; r = 3: 0.20 vs 0.25; r = 5: 0.13 vs 0.17.
- Calibration: probabilities below 0.2 are about right, but in 0.2 to 0.5 the true frequency is higher than predicted (e.g. 0.35 predicted vs 0.57 actual). On training data the mean probability matches the share (0.201).
- Costs for different r are in different units and must not be compared across r.

**Findings**
- For r = 3 and 5, the theoretical cutoff lands close to the empirical optimum. For r = 1 it does not, because validation has 30% positives against 20% in training: the model underestimates risk after the regime shift.
- This is the calibration/drift issue in miniature, and it connects to the oil-shock stress test.

**Be able to explain**
1. Why a missed spike costs more than a false alarm, and what r = 3 means (3 false alarms cost the same as one miss).
2. Where 1 / (1 + r) comes from: flag when the expected cost of a miss, r * p, exceeds the expected cost of a false alarm, (1 - p).
3. Why it needs calibrated probabilities.
4. Why r is an assumption that must be justified, and why we show a sweep (1, 3, 5) instead of one number.
5. Why the threshold must not be tuned on validation or test.
6. How to read a precision-recall curve: each point is one cutoff; moving down the cutoff raises recall and lowers precision.

---

## Step 8: Purged walk-forward cross-validation

**What we built**
- `purged_folds(...)`: a generator that yields (year, train_idx, val_idx). Validation fold k is one calendar year (2014 to 2023). Training is everything before it, minus a purge gap of H = 10 rows. An assertion in the generator checks that the last training label window ends before validation starts.
- For each fold, everything that learns from data is recomputed on that fold's training rows only: the 80th-percentile threshold and the labels, the scaler, and the logistic regression.
- Per-fold PR-AUC for logistic regression and for the persistence score, plus Brier score.
- Pooled out-of-fold (OOF) predictions across all folds, and cost-minimizing cutoffs for r = 1, 3, 5 chosen on them.
- The test block (2024 onward) is not used.

**Why**
- One validation block (step 2) gives a single, possibly lucky or unlucky, number. Walk-forward CV gives several, so we can see the spread.
- A rolling threshold per fold respects the definition in the project ("computed strictly on the training sample") and mimics real use: at each point in time you only know the past.
- Choosing the cutoff on OOF predictions from the development period keeps validation-style tuning away from the test block.

**Verified (scratch run)**

| Year | Train rows | Val rows | Threshold | Positives | Share | PR-AUC LR | PR-AUC persist | Brier |
|---|---|---|---|---|---|---|---|---|
| 2014 | 1010 | 261 | 0.150 | 20 | 0.077 | 0.310 | 0.310 | 0.064 |
| 2015 | 1271 | 261 | 0.143 | 119 | 0.456 | 0.577 | 0.573 | 0.258 |
| 2016 | 1532 | 261 | 0.151 | 10 | 0.038 | 0.143 | 0.127 | 0.056 |
| 2017 | 1793 | 258 | 0.146 | 0 | 0.000 | n/a | n/a | 0.006 |
| 2018 | 2051 | 261 | 0.142 | 1 | 0.004 | n/a | n/a | 0.012 |
| 2019 | 2312 | 259 | 0.137 | 0 | 0.000 | n/a | n/a | 0.005 |
| 2020 | 2571 | 260 | 0.133 | 127 | 0.488 | 0.776 | 0.759 | 0.212 |
| 2021 | 2831 | 259 | 0.137 | 38 | 0.147 | 0.109 | 0.109 | 0.136 |
| 2022 | 3090 | 259 | 0.137 | 162 | 0.625 | 0.778 | 0.792 | 0.234 |
| 2023 | 3349 | 250 | 0.142 | 67 | 0.268 | 0.365 | 0.343 | 0.196 |

- Scorable folds (at least 10 positives): 7. Mean PR-AUC: logistic 0.437 (std 0.279), persistence 0.430 (std 0.282). Mean Brier 0.118.
- Pooled OOF (2,589 rows, 21.0% positive): PR-AUC logistic 0.631, persistence 0.614.
- OOF cost-minimizing cutoffs: r = 1: 0.32 (theory 0.50), flags 19.4%, precision 0.613, recall 0.564; r = 3: 0.19 (theory 0.25), flags 33.2%, precision 0.505, recall 0.798; r = 5: 0.16 (theory 0.167), flags 39.6%, precision 0.453, recall 0.855.

**Findings**
- The two models are indistinguishable: the difference in mean PR-AUC (0.007) is tiny against the fold-to-fold std (0.28). With these four features, logistic regression adds almost nothing over persistence.
- Scores depend overwhelmingly on the period: 0.78 in 2020 and 2022, near 0.1 in 2016 and 2021. Regimes, not model choice, drive the variation.
- Theoretical cutoffs 1 / (1 + r) are close to the empirical ones for r = 3 and 5, further off for r = 1, as in step 7.

**Be able to explain**
1. Why expanding-window walk-forward with a purge, and not k-fold or `train_test_split`.
2. What the purge gap protects against and where the assertion enforces it.
3. Why the threshold, scaler and model are all re-fitted inside every fold.
4. Why fold scores vary so much and what that means for the claim "model A beats model B".
5. Why a fold with 0 or 1 positives cannot be scored with PR-AUC, and why we report pooled OOF too.
6. Why the cutoff is chosen on out-of-fold training-period predictions and not on the test block.

---

## Step 9: Tuning C, validation curve and learning curve

**What we built**
- `run_cv(make_model, n_recent=None)`: the step 8 loop wrapped in a function. For each fold it returns train PR-AUC and validation PR-AUC (validation only for folds with at least 10 positives). A fold whose training window contains only one class is skipped.
- Validation curve: `C` in 1e-4 ... 100 (log scale), mean train and validation PR-AUC across folds, with the fold standard deviation, plus pooled out-of-fold PR-AUC.
- Learning curve: fit on only the most recent 250, 500, 750, 1000 or all training rows of each fold (labels still use the full-training threshold), score on the same validation years.

**Why**
- Lecture 6: every model has a complexity dial; the validation curve shows where on the bias-variance U-curve we sit. For logistic regression the dial is `C` (small `C` = strong penalty = simpler model).
- The learning curve answers a different question: would more training data help?
- When two settings perform equally well out of sample, prefer the simpler one.

**Verified (scratch run, same folds as step 8)**

| C | Train PR-AUC | Val mean | Val std | Pooled OOF |
|---|---|---|---|---|
| 0.0001 | 0.439 | 0.412 | 0.290 | 0.577 |
| 0.001 | 0.444 | 0.420 | 0.287 | 0.602 |
| 0.01 | 0.448 | 0.432 | 0.281 | 0.626 |
| 0.1 | 0.447 | 0.436 | 0.279 | 0.630 |
| 1 | 0.446 | 0.437 | 0.279 | 0.631 |
| 10 | 0.446 | 0.437 | 0.278 | 0.631 |
| 100 | 0.446 | 0.437 | 0.278 | 0.631 |

| Training rows | Folds fitted | Folds scored | Train PR-AUC | Val mean | Val std |
|---|---|---|---|---|---|
| 250 | 9 | 7 | 0.358 | 0.338 | 0.184 |
| 500 | 10 | 7 | 0.355 | 0.396 | 0.250 |
| 750 | 10 | 7 | 0.394 | 0.386 | 0.254 |
| 1000 | 10 | 7 | 0.443 | 0.423 | 0.269 |
| all | 10 | 7 | 0.446 | 0.437 | 0.279 |

**Findings**
- The validation curve is flat for `C` >= 0.1; only very strong penalties (C <= 0.001) hurt slightly. The differences (0.41 to 0.44) are tiny against the fold std of 0.28, so every setting is statistically equivalent.
- Train and validation scores are almost identical (0.446 vs 0.437): no overfitting. The model is limited by its inputs (4 features, mostly current volatility), not by variance. This is the "both low and close" pattern from Lecture 6: more regularization or tuning will not help, better features or a more flexible model might.
- Choice: `C = 0.1` (simplest setting within noise of the best). It changes nothing material; the finding is that tuning `C` is not where gains are.
- Learning curve: validation PR-AUC rises from 0.34 (250 rows) to 0.44 (all rows) and is not fully flat, so more history helps a little. Caveat: "most recent n rows" also changes which regimes the model sees, so size and regime content are confounded.
- With only 250 rows, one fold (a calm period) had no high-volatility day in training and could not be fitted.

**Be able to explain**
1. What `C` does and its direction (inverse of the ridge penalty strength).
2. How to read a validation curve and why a flat curve with a small train/validation gap means high bias (or a noise limit), not overfitting.
3. Why we prefer the simpler model when scores are tied within noise.
4. What a learning curve tells us and why ours is confounded with market regime.
5. Why we conclude that the next gains must come from features or model family, not tuning `C`.

---

## Step 11a: Oil (Brent) feature group

**What was built**
- A new section at the end of `notebooks/02_feature_search.ipynb` (marked with its own header cell) that adds four oil features to the four price features: Brent 5-day return, Brent 20-day return, Brent 20-day realized volatility, and the 30-day rolling correlation between Brent and USD/NOK returns.
- A look-ahead (truncation) test for the oil features: max difference 0.0.
- The same model (unweighted logistic regression with a scaler), the same label and the same purged folds as before, so the only change is the added columns.

**Why**
- Oil is the most plausible outside driver of NOK. This is the first test of whether new information, not a new model, can beat the persistence baseline.

**Results**

| Setting | Price only | Price + oil | Persistence |
|---|---|---|---|
| Single split 2019 to 2023, PR-AUC | 0.654 | 0.656 | 0.654 |
| Single split, Brier | 0.163 | 0.160 | |
| Walk-forward mean PR-AUC (7 folds) | 0.437 | 0.429 | 0.431 |
| Walk-forward std across folds | 0.279 | 0.288 | 0.282 |

- Per year, oil is better in 4 of 7 folds (2014, 2020, 2021, 2023) and worse in 3 (2015, 2016, 2022). The mean difference is -0.007 with a std of 0.063.
- Correlation with future volatility: Brent 20-day volatility +0.24, Brent returns about -0.17, rolling correlation -0.06.

**Findings**
- Oil does not help in this form. The change is far smaller than the 0.06 spread of the per-fold differences, so the result is "no measurable gain", not "oil hurts".
- Brent volatility does correlate with future USD/NOK volatility (0.24) but is itself correlated with USD/NOK volatility, so it adds little beyond the price features.
- This is a result worth reporting plainly: one feature group, evaluated on the same folds, with no gain.

**Be able to explain**
1. Why each oil feature uses only information up to day t, and how the truncation test shows it.
2. Why the comparison changes only one thing (the columns).
3. Why a mean difference of -0.007 with a per-fold std of 0.063 means no real difference.
4. Why the gain, if any, may come from interactions (oil matters when VIX is high), which a linear model cannot represent, and so motivates the nonlinear models in step 10.
5. Caveats: Brent is forward-filled on holidays (about 4% zero-return days), and the Brent close (London) is earlier than the USD/NOK close.

---

## Step 11b: VIX and rates feature groups

**What was built**
- A second experiment section at the end of `notebooks/02_feature_search.ipynb` with its own header cell. VIX group: VIX level and its 5-day change. Rates group: US 10Y-2Y yield spread (level) and Fed Funds rate (level).
- Truncation test for the new features: max difference 0.0. (It cannot detect a publication delay; for Fed Funds that is handled in `src/data.py` by shifting the monthly value to the first day of the next month.)
- Five feature sets compared on the same model, label and folds: price only, + VIX, + rates, + VIX + rates, + oil + VIX + rates.

**Results**

| Feature set | Features | 2019-2023 PR-AUC | Brier | Walk-forward mean PR-AUC | Mean diff vs price only | Folds better (of 7) |
|---|---|---|---|---|---|---|
| Price only | 4 | 0.654 | 0.163 | 0.437 | | |
| + VIX | 6 | 0.672 | 0.154 | 0.419 | -0.018 | 3 |
| + rates | 6 | 0.411 | 0.251 | 0.389 | -0.048 | 3 |
| + VIX + rates | 8 | 0.441 | 0.244 | 0.364 | -0.073 | 3 |
| + oil + VIX + rates | 12 | 0.447 | 0.248 | 0.362 | -0.075 | 2 |
| Persistence | | 0.654 | | 0.431 | | |

- VIX level correlates 0.54 with future volatility, the strongest single feature so far, but it is largely redundant with the price volatility features.
- On the single split VIX gives a small gain (0.654 to 0.672) that does not hold up in the walk-forward average (0.437 to 0.419).
- The rates group hurts. The Fed Funds coefficient is the largest in the model (-1.28 standardized), and the damage is concentrated in 2022 (PR-AUC 0.778 to 0.558), when rates rose from near zero to levels never seen in the training data.

**Findings**
- None of the added groups beats the price-only model or the persistence baseline in the walk-forward test. More features did not mean better results; the 12-feature model is the worst (0.362).
- The rates failure is a non-stationarity problem: level features sit in long regimes, the model learns "low rates mean low volatility" from a few years, and the relationship breaks when the level moves outside the training range. This is the "calendar in disguise" risk noted before the experiment.
- Logistic regression is linear and extrapolates, so it is especially exposed. Tree models cannot extrapolate and may fail differently. Changes or ranks of rates (not levels) are the natural next try.
- Fold-to-fold noise (std about 0.28) is far larger than most differences, so only the large 2022 effect is clearly visible.

**Be able to explain**
1. Why VIX changes the single-split score but not the walk-forward score (one block can be lucky; the average over years is more reliable).
2. Why a level feature like Fed Funds can fail out of sample (distribution shift, extrapolation).
3. Why adding features can lower performance (more parameters to fit with the same noisy signal, and unstable relationships).
4. Why we change one group at a time.
5. What we would try next: changes in rates instead of levels, VIX as a ratio to its own history, and nonlinear models in step 10.

---

## Step 11c: Oil + VIX without rates, and rate changes

**What was built**
- A third experiment section at the end of `notebooks/02_feature_search.ipynb` with its own header cell: oil + VIX without any rate feature, and rate changes instead of levels (20-day change in the 10Y-2Y spread, 63-day change in Fed Funds). Truncation test: max difference 0.0.

**Results** (same model, label and folds)

| Feature set | Features | 2019-2023 PR-AUC | Walk-forward mean | Mean diff vs price only | Folds better (of 7) |
|---|---|---|---|---|---|
| Price only | 4 | 0.654 | 0.437 | | |
| + oil + VIX | 10 | 0.666 | 0.417 | -0.020 | 2 |
| + rate changes | 6 | 0.345 | 0.418 | -0.019 | 2 |
| + oil + VIX + rate changes | 12 | 0.359 | 0.407 | -0.030 | 3 |
| + oil + VIX + rate levels (earlier) | 12 | 0.447 | 0.362 | -0.075 | 2 |

**Findings**
- Without the rate levels, the loss shrinks from -0.075 to -0.020. The rate levels were the main source of the damage, mostly in 2022 (-0.25). The remaining -0.02 is within noise (fold std about 0.28).
- Oil + VIX is still not better than price only on average. It helps in 2020 and 2021 and hurts in 2014 to 2016, which is the same pattern as before: the extra features help in some regimes and cost in others.
- Rate changes fix the walk-forward problem (2022: -0.037 instead of -0.219) but fail on the single 2019-2023 split (0.345, Brier 0.295, close to the no-skill level 0.304). Checked: in 2010 to 2018 the 63-day Fed Funds change has std 0.10 and max 0.31, while in 2022 to 2023 it reaches 1.56 (15 standard deviations; 23% of validation days above 3 standard deviations). The scaler and model never saw such values, so the linear model extrapolates badly.
- So rate changes are less fragile than levels when the training window includes some hiking, and just as fragile when it does not. A linear model on standardized inputs is the issue, not only the level vs change choice.
- Overall: no feature group beats the price-only model or persistence. The inputs add little beyond current volatility, and unstable relationships make a linear model worse.

**Be able to explain**
1. Why removing the rate levels removed most of the loss (the 2022 regime break).
2. Why a change feature can still fail: the training range does not cover the new regime (extrapolation of a linear model).
3. Why the single split and the walk-forward average can disagree, and why the walk-forward is the better evidence.
4. Why tree models, which cannot extrapolate beyond the training range (they treat unseen values like the largest seen), may behave differently, and why that matters for step 10.
5. How to describe the result honestly: more information did not help this linear model; this does not show the information is useless.

---

## Step 11d: Range-based and longer-lag volatility features

**What was built**
- A fourth experiment section at the end of `notebooks/02_feature_search.ipynb` with its own header cell. Range-based features use the daily high and low: Parkinson volatility (5-day and 20-day) and the 14-day average true range (ATR) as a share of price. Longer-lag features: 60-day volatility and the ratio 20-day / 60-day. Truncation test: max difference 0.0.
- Same model, label and folds. A final cell scores the volatility measures themselves as persistence rules.

**Results**

| Feature set | Features | 2019-2023 PR-AUC | Walk-forward mean | Mean diff vs price only | Folds better (of 7) |
|---|---|---|---|---|---|
| Price only | 4 | 0.654 | 0.437 | | |
| + range-based | 7 | 0.640 | 0.428 | -0.009 | 3 |
| + longer lags | 6 | 0.639 | 0.415 | -0.022 | 0 |
| + range + longer lags | 9 | 0.651 | 0.434 | -0.002 | 4 |

| Persistence rule using | Walk-forward PR-AUC |
|---|---|
| vol_20d (close-to-close) | 0.431 |
| park_20d (high-low) | 0.434 |
| atr_14d_pct | 0.418 |
| vol_60d | 0.394 |

**Findings**
- The range-based measures are better single predictors than their close-to-close counterparts: the 5-day Parkinson estimator correlates 0.55 with future volatility vs 0.38 for the 5-day close-to-close version, because the high and low use more of each day's information.
- That does not translate into a better model. Adding them changes the walk-forward mean by -0.009 to -0.002, well inside noise. The 20-day Parkinson persistence rule (0.434) is also about equal to the close-to-close rule (0.431).
- Range features make results more volatile across years: +0.11 in 2022 and +0.05 in 2015, but -0.12 in 2023 and -0.09 in 2014. The spread across folds rises (0.28 to 0.31 and 0.32).
- Longer lags are slightly worse in every scored fold (0 of 7), consistent with a 10-day target depending on recent, not distant, volatility.
- Conclusion: the input side is saturated for this setup. Better volatility measures, outside features and rates all land within noise of the price-only model, and none consistently beats the persistence baseline.

**Be able to explain**
1. What the Parkinson estimator and ATR are, and why high-low data is more informative than the close alone.
2. Why a better single-feature correlation does not guarantee a better model (the 20-day volatility already carries most of the information; the new features are highly correlated with it).
3. Why more correlated features do not help a linear model much (multicollinearity, the information is redundant).
4. Why we keep using walk-forward average and the fold spread, not one block.
5. What this says about the project: further gains likely need nonlinear models, or the honest finding is that persistence is hard to beat.

---

## Step 11e: Tree models (random forest and gradient boosting)

**What was built**
- A fifth experiment section at the end of `notebooks/02_feature_search.ipynb` with its own header cell. `RandomForestClassifier` (300 trees, depth 5, minimum leaf 20) and `HistGradientBoostingClassifier` (depth 3, learning rate 0.05, 200 iterations, minimum leaf 50), both with fixed modest settings, not tuned on the validation years. No scaler. Compared with logistic regression on three feature sets: price only (4), price + oil + VIX (10) and all features (17).

**Results**

| Features | Model | 2019-2023 PR-AUC | Walk-forward mean | Std | Mean Brier |
|---|---|---|---|---|---|
| Price only | Logistic | 0.654 | 0.437 | 0.279 | 0.118 |
| Price only | Random forest | 0.505 | 0.420 | 0.242 | 0.119 |
| Price only | Boosting | 0.499 | 0.401 | 0.258 | 0.123 |
| Price + oil + VIX | Logistic | 0.666 | 0.417 | 0.295 | 0.124 |
| Price + oil + VIX | Random forest | 0.561 | 0.405 | 0.253 | 0.122 |
| Price + oil + VIX | Boosting | 0.509 | 0.374 | 0.233 | 0.135 |
| All 17 features | Logistic | 0.442 | 0.375 | 0.269 | 0.154 |
| All 17 features | Random forest | 0.470 | 0.382 | 0.267 | 0.127 |
| All 17 features | Boosting | 0.311 | 0.314 | 0.201 | 0.169 |
| Persistence | | 0.654 | 0.431 | 0.282 | |

**Findings**
- Trees do not beat logistic regression or persistence on any feature set. Random forest is within 0.02 of logistic on the same features in the walk-forward average and clearly worse on the single split (0.505 vs 0.654 on price only). Boosting is worse everywhere.
- Adding features hurts the trees too. The random forest with 17 features (0.382) is below the random forest with 4 (0.420). Boosting falls from 0.401 to 0.314. So the loss from extra features is not only a linear-model problem, which supports the explanation that the extra inputs add noise and unstable relationships, not only extrapolation errors.
- The random forest spreads its importance over the volatility measures (Parkinson 20-day 0.23, 20-day volatility 0.18, ATR 0.13) and gives 5% to the Fed Funds level and 4% to the yield slope, which are regime markers. Oil and VIX features get small shares.
- Brier is no better for the trees, and boosting is worse, so they are not better calibrated either.
- Possible reasons trees lose on the single split (hypotheses, not tested): the ranking inside the high-volatility region is coarse because tree probabilities are piecewise constant, while the logistic probability rises smoothly with volatility; and 2019-2023 contains more extreme volatility than training, which a tree puts into its top leaf.
- Caveat: the trees were not tuned, so a tuned version could do somewhat better. Given the noise level (fold std about 0.25) and the risk of overfitting the validation years by tuning, a large gain is unlikely.

**Be able to explain**
1. What a random forest and gradient boosting are, and why trees can represent interactions and thresholds.
2. Why trees cannot extrapolate beyond the training range, and why this was a hoped-for advantage.
3. Why we fixed modest hyperparameters instead of tuning them on the same validation years.
4. Why more flexible models and more features did not help: the signal is mostly current volatility and noise dominates; flexibility adds variance without adding information.
5. Why logistic regression with four features is hard to beat here (the bias-variance trade-off favours the simple model).
6. How to report it honestly: a correctly validated null result, with the baseline ladder complete for linear and tree models.

---

## Step 11f: Targeted lags, five models

**What was built**
- A sixth experiment section at the end of `notebooks/02_feature_search.ipynb` with its own header cell. Targeted lag features instead of lagging everything: volatility path (5-day change in `vol_20d`, `vol_5d` lagged 5 and 10 days), VIX history (level, 5/10/20-day changes, level relative to its 60-day average) and oil history (Brent 5-day return today and lagged 5 and 10 days, Brent 20-day volatility). Truncation test: max difference 0.0.
- Five models with settings fixed in advance: logistic (L2), lasso logistic (L1, C = 0.1), random forest, gradient boosting, and the average of logistic and random forest probabilities. 5 feature sets x 5 models = 25 combinations, all on the same walk-forward folds.

**Results** (walk-forward mean PR-AUC, 7 folds; persistence = 0.431)

| Features | Logistic | Lasso | Random forest | Boosting | LR+RF avg |
|---|---|---|---|---|---|
| Price only | 0.437 | 0.437 | 0.420 | 0.401 | 0.433 |
| + vol path | 0.419 | 0.424 | 0.392 | 0.396 | 0.414 |
| + VIX history | 0.404 | 0.416 | 0.396 | 0.376 | 0.408 |
| + oil history | 0.429 | 0.429 | 0.400 | 0.403 | 0.425 |
| + all lags | 0.399 | 0.412 | 0.395 | 0.377 | 0.406 |

- The top three of 25 are all price-only models (lasso 0.437, logistic 0.437, LR+RF average 0.433). Every lag set is below price only for every model.
- Price-only logistic beats persistence in 6 of 7 folds, but by only 0.006 on average (std of the difference 0.013). Consistent but tiny; 6 of 7 has a one-sided sign-test p of about 0.06, so not significant.
- The lasso, fitted on all lags, switches off 5 of 16 features and keeps `vol_20d` as by far the largest coefficient (0.76). It keeps VIX level (0.27) and some changes, but they do not improve out-of-sample ranking.
- Single split 2019-2023: lasso 0.656, logistic 0.654, persistence 0.654.

**Findings**
- History of volatility, VIX and oil does not add usable information beyond the current volatility features, for linear or tree models.
- The lasso hurts less than plain logistic when many features are added (0.412 vs 0.399 with all lags), which is the expected effect of L1 regularization, but it still does not beat the small model.
- Selection bias: with 25 combinations on 7 folds, the top score is optimistic. Here the top is the simplest model, so selection bias does not change the conclusion.
- Overall conclusion after steps 11a to 11f: the best model is price-only logistic regression (or its lasso version), essentially tied with persistence. No feature group, lag design or model family tested gives a gain larger than the noise.

**Be able to explain**
1. Why we added targeted lags instead of lagging every feature (column count vs about 2,300 training rows, collinearity).
2. What L1 (lasso) regularization does and why it switches features off.
3. What selection bias is, and why choosing the best of 25 on the same folds overstates the winner.
4. How to read "6 of 7 folds but 0.006 on average": consistent, but too small to matter or to be significant.
5. Why averaging two models can smooth results but does not create information.

---

## Step 12a: Onset evaluation (secondary metric)

**Decision (made before running):** overall walk-forward PR-AUC stays the headline metric. Onset PR-AUC is a pre-declared secondary analysis.

**What was built**
- A new evaluation section at the end of `notebooks/02_feature_search.ipynb` with its own header cell. Out-of-fold predictions for persistence and 8 candidate models chosen from earlier experiments before seeing onset results.
- **Onset candidate:** a validation day where `vol_20d` is below the persistence threshold (80th percentile of `vol_20d` in that fold's training data), so persistence says calm. **Onset positive:** such a day whose next 10 days are high-volatility. Models are trained as before; only the scoring is restricted.

**Data**
- 2,093 onset days pooled, 245 onset positives (share 0.117). Onsets are 45% of all positives. Seven folds have at least 10 onset positives (2014, 2015, 2016, 2020, 2021, 2022, 2023).

**Results**

| Model | Overall mean | Overall pooled | Onset mean (folds) | Onset pooled |
|---|---|---|---|---|
| Persistence (`vol_20d`) | 0.431 | 0.614 | 0.481 | 0.378 |
| LR, price only | 0.437 | 0.631 | 0.474 | 0.378 |
| Lasso, price only | 0.437 | 0.630 | 0.474 | 0.377 |
| RF, price only | 0.420 | 0.547 | 0.479 | 0.343 |
| LR, + oil + VIX | 0.417 | 0.588 | 0.417 | 0.297 |
| LR, + VIX history | 0.404 | 0.619 | 0.392 | 0.323 |
| LR, + oil history | 0.429 | 0.589 | 0.472 | 0.307 |
| LR, + range-based | 0.428 | 0.597 | 0.441 | 0.342 |
| RF, all features | 0.382 | 0.468 | 0.408 | 0.323 |
| Onset no-skill | | | | 0.117 |

**Findings**
- Persistence is **not** useless on onsets. Its pooled onset PR-AUC is 0.378 against a no-skill level of 0.117 (about 3.2 times). Among calm days, a higher `vol_20d` still ranks the coming spikes well, because many onsets start from volatility just below the threshold. The hypothesis that onsets are where persistence fails is rejected.
- No candidate beats persistence on onsets. Price-only models tie it; every model with outside features is lower on average.
- Outside features swing strongly by year on onsets: LR + oil + VIX gains +0.27 in 2020 and +0.08 in 2021 (global risk shocks) but loses 0.32 in 2016 and 0.28 in 2022. Oil history gains +0.20 in 2014 (oil collapse) and loses 0.32 in 2016. The drivers of NOK volatility change between episodes, which a single model fitted on past episodes cannot follow.
- 2021 remains the hard year: persistence scores 0.111 on onsets against a no-skill of 0.148; VIX features lift it to about 0.17 to 0.19.
- Caveats: onset days in one episode are not independent, so the effective sample is a handful of episodes; the threshold "just below" the persistence cut includes many near-misses. A stricter definition (for example `vol_20d` below its training median) would isolate deep-calm starts. Not run yet.

**Be able to explain**
1. Why the overall label favours persistence, and what the onset evaluation isolates.
2. Why we fixed the headline metric before looking (avoids moving the goalposts).
3. Why persistence still works on onsets (ranking by `vol_20d` among calm days; volatility rises gradually before most episodes).
4. Why VIX helps in 2020 and hurts in 2016 and 2022 (global risk-driven vs oil- or rates-driven NOK episodes).
5. Why the effective sample is a handful of episodes, not hundreds of days.

---

## Step 12b: HAR structure and log-transformed volatility

**What was built**
- A new section at the end of `notebooks/02_feature_search.ipynb` with its own header cell. HAR daily term `vol_1d` = sqrt(252) x |r_t| (floored at 0.01% per day because 4 days have a zero return), alongside the weekly (`vol_5d`), monthly (`vol_20d`) and an optional quarterly (`vol_60d`) term.
- Log transform of the volatility columns inside the pipeline with `ColumnTransformer` + `FunctionTransformer(np.log)`. No fitted parameters, so no leakage. The volatility ratio is dropped in the log sets because log(vol_5d) - log(vol_20d) makes it an exact linear combination.
- Logistic (L2) and lasso (L1, C = 0.1) on raw and log inputs, and the random forest with and without HAR terms. Scored on overall PR-AUC (headline) and onset PR-AUC (secondary).

**Skewness:** the log brings the volatility features close to symmetric (vol_5d 2.83 to -0.27, vol_20d 2.60 to 0.19). The daily term is the noisiest (correlation 0.24 with future volatility vs 0.47 for `vol_20d`).

**Results**

| Model | Overall mean | Overall pooled | Onset mean | Onset pooled | Overall wins vs persistence |
|---|---|---|---|---|---|
| Persistence | 0.431 | 0.614 | 0.481 | 0.378 | |
| LR raw, price only | 0.437 | 0.631 | 0.474 | 0.378 | 6/7 |
| LR log, price only | 0.439 | 0.633 | 0.475 | 0.374 | 5/7 |
| LR raw, HAR (1d, 5d, 20d) | 0.437 | 0.629 | 0.473 | 0.369 | 6/7 |
| LR log, HAR (1d, 5d, 20d) | 0.438 | 0.631 | 0.477 | 0.374 | 6/7 |
| LR log, HAR + 60d | 0.433 | 0.637 | 0.434 | 0.333 | 3/7 |
| Lasso log, HAR + 60d | 0.426 | 0.632 | 0.428 | 0.329 | 2/7 |
| RF, price only | 0.420 | 0.547 | 0.479 | 0.343 | 4/7 |
| RF, HAR + 60d | 0.389 | 0.525 | 0.469 | 0.323 | 2/7 |

**Findings**
- The log transform makes the inputs well-behaved but changes the scores by at most 0.002, which is noise. The ranking of days barely changes because the log is monotone and the model is dominated by one feature.
- The HAR daily term adds nothing: its coefficient in the log model is 0.04 against 0.56 for `vol_20d`. A single day's return is too noisy to say much about the next 10 days on top of the 5- and 20-day measures.
- The quarterly term hurts onsets clearly (onset mean 0.475 to 0.434, worse than persistence in 6 of 7 folds). In the 2010-2018 fit it gets the largest coefficient (1.00 vs 0.56 for `vol_20d`), so the model leans on slow memory, which reacts late when a regime starts from calm.
- Overall conclusion unchanged: the best model is a price-only logistic regression (raw or log), essentially tied with persistence on both metrics.

**Be able to explain**
1. What the HAR model is (daily, weekly, monthly components) and why it is the standard benchmark.
2. Why log-transforming skewed features is good practice for logistic regression, and why it barely changed our scores (monotone transform; one dominant feature).
3. Why a transform without fitted parameters cannot leak, and why we still put it in the pipeline.
4. Why the volatility ratio becomes redundant after the log (exact collinearity).
5. Why a long-memory feature hurts onset detection (it reacts slowly to a new regime).

---

## Step 12c: Jump and tail measures

**What was built**
- A new section at the end of `notebooks/02_feature_search.ipynb` with its own header cell. Jumps: largest absolute daily return over 5 and 20 days. Tails: realized kurtosis over 20 days, 20 x sum(r^4) / (sum(r^2))^2. Asymmetry: upside semivolatility over 20 days (days when USD/NOK rose, i.e. NOK weakened) and the upside share of the 20-day variance. Truncation test: max difference 0.0.
- Logistic regression on raw and log inputs (log of the volatility-type columns, inside the pipeline), random forest, and lasso on the full set. Scored on overall PR-AUC (headline) and onset PR-AUC (secondary).

**Correlations:** `max_abs_20d` and `semi_up_20d` correlate about 0.91 with `vol_20d`, so they mostly repeat it. Kurtosis (0.04) and the upside share (0.07) are nearly uncorrelated with future volatility.

**Results** (persistence: overall 0.431, onset pooled 0.378)

| Model | Overall mean | Onset mean | Onset pooled | Overall wins vs persistence |
|---|---|---|---|---|
| LR raw, price only | 0.437 | 0.474 | 0.378 | 6/7 |
| LR log, price only | 0.438 | 0.488 | 0.370 | 4/7 |
| LR log, + jumps | 0.439 | 0.493 | 0.339 | 6/7 |
| LR log, + tails | 0.434 | 0.466 | 0.342 | 5/7 |
| LR log, + asymmetry | 0.435 | 0.438 | 0.344 | 3/7 |
| LR log, + all jump/tail | 0.424 | 0.436 | 0.329 | 2/7 |
| Lasso log, + all jump/tail | 0.435 | 0.450 | 0.345 | 3/7 |
| RF, + all jump/tail | 0.362 | 0.380 | 0.304 | 1/7 |

**Findings**
- No jump or tail group beats the price-only model in a way that survives both onset measures. Jumps raise the onset fold mean slightly (0.488 to 0.493) but lower the pooled onset score (0.370 to 0.339). When the two disagree, the difference is noise.
- Tails and asymmetry hurt onsets (worse than persistence in 5 to 6 of 7 folds). The random forest is hurt most, as in every earlier experiment.
- The lasso on the full set keeps `vol_20d` (1.34) and switches off every other volatility-type measure. It keeps kurtosis (-0.17) and the upside share (-0.09) with **negative** signs:
  - High kurtosis means one day dominates the 20-day window, so `vol_20d` overstates the persistent part of volatility and the regime is less likely to continue. This makes sense.
  - A larger upside share (more of the variance from NOK weakening) is linked to slightly *less* future volatility in 2010-2018. The asymmetry hypothesis (NOK sell-offs are more persistent) is not supported in this sample.
- Overall conclusion unchanged: price-only logistic regression (raw or log) is the best model, essentially tied with persistence.

**Be able to explain**
1. What jumps, realized kurtosis and semivariance measure, and why they could matter in principle.
2. Why features that correlate 0.9 with `vol_20d` add almost nothing (redundancy).
3. Why the negative kurtosis coefficient makes sense (a single jump inflates `vol_20d` without lasting).
4. Why a hypothesis from the literature (asymmetry) can fail in a specific market and sample, and why that is a valid finding.
5. Why we require a gain on both the fold mean and the pooled score before calling it real.

---

## Step 12d: Cross-FX volatility spillover

**What was built**
- A new section at the end of `notebooks/02_feature_search.ipynb` with its own header cell. 5- and 20-day realized volatility of USD/SEK and EUR/USD, and the 5- and 20-day NOK minus SEK volatility spread. Truncation test: max difference 0.0.
- Data check first: no suspicious single-day jumps in USD/SEK or EUR/USD (moves above 3% match known events), and daily returns line up with USD/NOK at lag 0 (correlation 0.77 and 0.70, about 0 at lag -1 and +1), so there is no timing look-ahead.
- Logistic regression raw and log, random forest, and lasso on the full set. Overall PR-AUC (headline) and onset PR-AUC (secondary).

**Results** (persistence: overall 0.431, onset mean 0.481, onset pooled 0.378)

| Model | Overall mean | Onset mean | Onset pooled |
|---|---|---|---|
| LR log, price only | 0.438 | 0.488 | 0.370 |
| LR log, + SEK vol | 0.414 | 0.413 | 0.339 |
| LR log, + EUR vol | 0.424 | 0.404 | 0.355 |
| LR log, + NOK-SEK spread | 0.419 | 0.428 | 0.340 |
| LR log, + all cross-FX | 0.405 | 0.351 | 0.330 |
| Lasso log, + all cross-FX | 0.411 | 0.375 | 0.350 |
| RF, + all cross-FX | 0.400 | 0.416 | 0.330 |

**Findings**
- Every cross-FX group lowers both the headline and the onset score, for every model. The full set is the worst on onsets (0.351 vs 0.488).
- The damage is concentrated in 2014: onset PR-AUC falls from 0.648 (price only) to 0.172 with SEK volatility and 0.198 with the NOK-SEK spread. The 2014 episode was the oil collapse, a Norway-specific shock that started while SEK and EUR were calm. A model trained on 2010-2013, when NOK and SEK moved together, learned that calm peers mean calm NOK, which was wrong in exactly that episode.
- The lasso keeps `vol_20d` (1.07) as the main feature, plus some EUR 5-day volatility (0.43). Peer volatility is mostly redundant with NOK's own volatility (SEK 20-day correlates 0.74 with `vol_20d`).
- Overall conclusion unchanged: price-only logistic regression is best, essentially tied with persistence.

**Be able to explain**
1. Why peer-currency volatility could in principle separate global from Norway-specific shocks.
2. Why we checked the date alignment of the other Yahoo series before using them.
3. Why the 2014 oil shock broke the cross-FX model (relationship learned in a period of co-movement did not hold in a Norway-specific shock).
4. Why redundancy (high correlation with `vol_20d`) limits what peer volatility can add.

---

## Step 12e: Oil implied volatility (OVX)

**What was built**
- `src/data.py`: added FRED `OVXCLS` (CBOE crude oil volatility index) as column `ovx`, forward-filled over holidays like VIX. Only OVX was downloaded; `merged.parquet` was rebuilt from the existing raw files and checked to be identical except for the new column (4,345 rows). OVX is based on WTI options, not Brent, and peaks at 325 in April 2020.
- A new section at the end of `notebooks/02_feature_search.ipynb` with its own header cell. Features: OVX level, 5- and 20-day changes, level relative to its 60-day average. Compared against the earlier Brent group on the same folds. Truncation test: max difference 0.0.

**Results** (persistence: overall 0.431, onset mean 0.481, onset pooled 0.378)

| Model | Overall mean | Overall pooled | Onset mean | Onset pooled | Overall wins vs persistence |
|---|---|---|---|---|---|
| LR log, price only | 0.438 | 0.632 | 0.488 | 0.370 | 4/7 |
| LR log, + Brent group | 0.433 | 0.588 | 0.448 | 0.316 | 4/7 |
| LR log, + OVX level | **0.450** | 0.626 | 0.480 | 0.369 | 5/7 |
| LR log, + OVX changes | 0.428 | 0.606 | 0.430 | 0.317 | 4/7 |
| LR log, + all OVX | 0.443 | 0.597 | 0.487 | 0.364 | 4/7 |
| Lasso log, + all OVX | 0.440 | 0.612 | 0.479 | 0.375 | 4/7 |
| RF, + OVX level | 0.396 | 0.524 | 0.427 | 0.326 | 2/7 |

Onset PR-AUC by year, LR log:

| Year | Persistence | Price only | + Brent | + OVX level |
|---|---|---|---|---|
| 2014 | 0.623 | 0.648 | 0.764 | 0.830 |
| 2015 | 0.472 | 0.473 | 0.558 | 0.604 |
| 2016 | 0.359 | 0.449 | 0.044 | 0.091 |
| 2020 | 0.472 | 0.443 | 0.514 | 0.367 |
| 2021 | 0.111 | 0.113 | 0.147 | 0.183 |
| 2022 | 0.913 | 0.899 | 0.759 | 0.929 |
| 2023 | 0.418 | 0.391 | 0.349 | 0.359 |

**Findings**
- OVX level is the first outside feature with a positive headline result: 0.450 vs 0.438 for the same model on price only (+0.012) and +0.020 vs persistence (better in 5 of 7 folds). It is also the first outside feature the lasso keeps with a sizeable coefficient (log OVX 0.38, next to log `vol_20d` 1.20).
- It is not a robust improvement. The pooled overall score is slightly lower (0.626 vs 0.632) and the pooled onset score is unchanged (0.369 vs 0.370). The fold mean and the pooled score disagree, and the gain is small against the noise.
- The year pattern fits the economics: forward-looking oil volatility helps most in the oil-driven episodes (onsets 2014: 0.648 to 0.830; 2015: 0.473 to 0.604) and in 2021, and is neutral in 2022. It fails badly in 2016 (0.449 to 0.091), when oil volatility stayed high after the crash but NOK calmed, and in 2020, when the stress was global, not oil-specific.
- OVX does better than the Brent realized-volatility group on every summary measure, supporting the idea that forward-looking (implied) volatility carries more than backward-looking (realized) volatility.
- Multiple testing: this is roughly the tenth feature group tried. A gain of about 0.01 in one of them is within what chance alone would produce, so OVX is a candidate, not a confirmed improvement.

**Be able to explain**
1. The difference between implied (OVX, from option prices, forward-looking) and realized volatility (from past returns).
2. Why OVX helps in 2014-2015 (oil-driven NOK shock) and hurts in 2016 and 2020 (oil stress without NOK stress; global, not oil, shock).
3. Why the fold-mean gain and the pooled score disagree, and why we do not call it a confirmed improvement.
4. What multiple testing means here, and why trying many groups makes one small win expected.
5. How the data was added without changing anything else (download one series, rebuild from raw, assert the other columns are identical).

---

## Step 10: k-NN, naive Bayes, SVM and polynomial logistic regression

**What was built**
- A new section at the end of `notebooks/02_feature_search.ipynb` with its own header cell. All models use the same four price features, with `vol_5d` and `vol_20d` log-transformed inside the pipeline, then scaled (naive Bayes also run on raw inputs). Same purged yearly folds and label.
- k-NN with k = 5, 15, 50, 150, 300; Gaussian naive Bayes; SVM with RBF kernel and C = 0.1, 1, 10 (ranked by its decision score, since it gives no probability); logistic regression on polynomial features of degree 1, 2, 3. Validation curves for k, C and degree, a paired per-fold comparison, and a calibration table for naive Bayes.

**Results** (persistence: overall 0.431, onset pooled 0.378)

| Model | Overall mean | Overall pooled | Onset pooled | Pooled Brier |
|---|---|---|---|---|
| Logistic, log inputs (reference) | **0.438** | **0.632** | **0.370** | **0.116** |
| k-NN k=5 | 0.378 | 0.443 | 0.225 | 0.144 |
| k-NN k=150 | 0.386 | 0.545 | 0.306 | 0.124 |
| k-NN k=300 | 0.412 | 0.577 | 0.296 | 0.127 |
| Naive Bayes raw | 0.411 | 0.564 | 0.270 | 0.139 |
| Naive Bayes log | 0.403 | 0.540 | 0.277 | 0.136 |
| SVM C=0.1 | 0.372 | 0.482 | 0.219 | |
| SVM C=10 | 0.343 | 0.422 | 0.243 | |
| Polynomial LR degree 2 | 0.423 | 0.592 | 0.365 | 0.122 |
| Polynomial LR degree 3 | 0.387 | 0.513 | 0.296 | 0.129 |

**Findings**
- No family beats the logistic regression, and none beats persistence on average. Logistic regression is best on every summary measure, including calibration (Brier 0.116).
- The validation curves all point the same way: **the simpler setting is better.**
  - k-NN improves steadily as k grows (0.378 at k=5 to 0.412 at k=300): more averaging (more bias, less variance) helps, and the best k-NN is the smoothest one.
  - SVM gets worse as C grows (0.372 to 0.343): a more flexible boundary fits noise.
  - Polynomial degree 1 (plain logistic) is best; degree 2 is slightly worse and degree 3 clearly worse. This is the right half of the U-curve: added flexibility raises variance without reducing bias.
- Naive Bayes is badly overconfident: when it predicts 0.9 to 1.0 the actual share is 0.72, and its lowest bin predicts 0.03 vs 0.07 actual. The cause is the independence assumption: `vol_5d`, `vol_20d` and the ratio carry much of the same information, so naive Bayes counts the same evidence several times. The log transform helps the normality assumption but not the independence assumption.
- SVM is the worst family (0.343 to 0.372). With noisy, overlapping classes and a target driven by one feature, a flexible kernel boundary has nothing to gain. Its score is also not a probability, so it cannot be used for the cost-based cutoff without extra calibration.

**Overall conclusion of the model ladder (steps 5 to 11e and 10)**
- Dummy < SVM < k-NN, naive Bayes, boosting < random forest < logistic regression, which is tied with persistence.
- The signal is one-dimensional (current volatility) and noisy, so the bias-variance trade-off favours the simplest model. Every move toward flexibility (smaller k, larger C, higher degree, trees, more features) lowered the out-of-sample score.

**Be able to explain**
1. How k-NN predicts, why small k means high variance, and why our best k is the largest.
2. Naive Bayes' two assumptions, which one breaks here and how that shows up as overconfidence in the calibration table.
3. What the RBF kernel and C do in an SVM, and why it gives a score, not a probability.
4. What polynomial features add, and how the degree curve shows the U-curve (we are on the overfitting side).
5. Why all four curves point to the simplest model (low signal-to-noise; one dominant feature).

---

## Step 12f: final feature round (pre-declared before any data was pulled)

**Why a pre-declared round**
About ten feature groups and eight model families have now been tried on the same seven folds. The fold-to-fold spread is about 0.28, so the best of many small differences is partly luck (multiple testing). This round is written down before the data is pulled or any result is seen, and it closes the feature search.

**Groups (each added on its own to the four price features, log logistic regression)**
- A. News uncertainty: US Economic Policy Uncertainty, daily (FRED `USEPUINDXD`). Features: log of its 20-day mean, and the 5-day mean relative to the 60-day mean. Lagged one day (the index is compiled after newspapers are published).
- B. VIX term structure: VIX / 3-month VIX (FRED `VIXCLS`, `VXVCLS`). Features: the ratio, and a flag for ratio > 1 (inverted curve = acute stress).
- C. Geopolitical risk: daily GPR index (Caldara and Iacoviello, public download). Same transforms and one-day lag as A.

**Decision rule (fixed in advance)**
A group is adopted only if, against price-only log logistic regression, it
1. beats it on both the fold-mean and the pooled overall PR-AUC,
2. wins at least 5 of 7 scorable folds, and
3. does not lower the pooled onset PR-AUC.

Even if adopted, it is reported as a variant, not the headline model. After this round no more features are added; the next steps are locking the model, the cost-based threshold, the 2014-2015 stress test and the one-time test evaluation.

**Data added** (`src/data.py`): `VXVCLS` and `USEPUINDXD` from FRED, and the daily GPR index from the authors' public .xls file (read with `xlrd`, added to `requirements.txt`). Only these three series were downloaded; the merged table was rebuilt and checked to be identical in every existing column (4,345 rows). EPU and GPR are moved one calendar day later before forward-filling (publication lag). Truncation test passes.

**Results** (log logistic regression, persistence: overall 0.431, onset pooled 0.378)

| Group | Overall mean | Overall pooled | Fold wins vs price only | Onset pooled | Adopt? |
|---|---|---|---|---|---|
| Price only (reference) | 0.438 | 0.632 | | 0.370 | |
| A. News uncertainty (EPU) | 0.428 | 0.631 | 3/7 | 0.388 | No (fails 1, 2) |
| B. VIX term structure | 0.423 | 0.635 | 4/7 | 0.357 | No (fails 1, 2, 3) |
| C. Geopolitical risk (GPR) | 0.410 | 0.599 | 2/7 | 0.332 | No (fails all) |

**Findings**
- No group passes the pre-declared rule. The feature search is closed; the headline model is price-only log logistic regression.
- The VIX term structure has the highest raw correlation with forward volatility of any outside feature (0.29), but adds nothing once current NOK volatility is in the model: its information is already in `vol_5d` and `vol_20d`. It collapses in the 2014 fold (0.306 to 0.180), an oil-driven NOK shock with no equity stress.
- EPU helps a little on onsets (0.370 to 0.388) but lowers the fold mean; the training coefficient on `epu_rel` is negative, which is hard to interpret. Not robust.
- GPR is the clearest example of drift: in 2010-2018 geopolitical news did not coincide with NOK stress, so the model learned a negative coefficient, and in 2022 (Ukraine) it then lowered the alarm (onset 0.899 to 0.682).
- GPR is subject to occasional revision by its authors and only the current vintage is available, a small extra caveat.

**Be able to explain**
1. Why the round was pre-declared, and why the decision rule was written down before seeing results.
2. What the VIX term structure measures, and why a feature can correlate with the target yet add nothing to a model (it overlaps with what is already in).
3. Why GPR hurt in 2022 even though 2022 was a geopolitical shock (sign learned in a period when the relationship did not hold).
4. How a publication lag is handled (move the value one day later before use).

---

## Step 13: model locked, cost-based alert threshold

**Locked model (written before the threshold work)**
- Headline: logistic regression (L2, C=1) on `vol_5d`, `vol_20d`, `vol_ratio`, `ret_5d`, with `vol_5d` and `vol_20d` log-transformed, standardized inside the pipeline. Label threshold = 80th percentile of training forward volatility, recomputed per fold. H = 10.
- Pre-declared variant: the same model plus OVX level (`ovx_level` logged, `ovx_rel_60d`), the only candidate from the feature search.
- Comparison rule: persistence (20-day volatility).
- No further changes to features, model or hyperparameters after this point.

**Threshold protocol (written before running)**
- Cost of a strategy = FP + r * FN (a false alarm costs 1, a missed high-volatility period costs r). Reported per 100 days.
- r is not picked here: results are shown for r = 1, 2, 3, 5, 10, and the headline r is chosen with a justification before the test set is opened.
- The alert threshold for validation year Y is chosen only from out-of-fold predictions for earlier years (2012 up to Y-1), minimising the cost. Nothing from year Y is used.
- Compared on 2014-2023: never alert, always alert, persistence with a tuned volatility cutoff, logistic with a tuned probability cutoff, logistic with the theory cutoff p* = 1/(1+r) (no tuning; valid only if probabilities are calibrated), and the OVX variant.

**Results: cost per 100 days, 2014-2023** (lower is better; cutoffs chosen on earlier years only)

| Strategy | r=1 | r=2 | r=3 | r=5 | r=10 |
|---|---|---|---|---|---|
| Never alert | 21.0 | 42.0 | 63.0 | 105.1 | 210.1 |
| Always alert | 79.0 | 79.0 | 79.0 | 79.0 | 79.0 |
| Persistence (tuned cutoff) | 20.3 | 28.4 | 38.5 | 41.4 | 65.9 |
| Logistic (tuned cutoff) | 19.9 | 29.5 | 36.3 | 39.8 | 57.7 |
| **Logistic (theory cutoff 1/(1+r))** | **17.3** | **25.3** | **31.4** | **36.8** | **53.1** |
| OVX variant (theory cutoff) | 16.4 | 25.0 | 30.1 | 40.9 | 51.6 |

**Findings**
- The locked logistic model with the theory cutoff p > 1/(1+r) is cheaper than tuned persistence at every cost ratio, by 10-20% (e.g. r=3: 31.4 vs 38.5; r=10: 53.1 vs 65.9). This is the first result where the model clearly beats the persistence rule.
- The gain comes from the probabilities, not the ranking. With a tuned cutoff, logistic is only about as good as persistence (it ranks no better, as PR-AUC showed). The theory cutoff needs no tuning; tuning a cutoff on earlier years is noisy, because several years (2017-2019) have almost no high-volatility days, so the chosen cutoff jumps around.
- The theory cutoff works because the model is reasonably calibrated: e.g. predicted 0.03 vs actual 0.02, 0.14 vs 0.12, 0.83 vs 0.82. It is slightly too low in the 0.2-0.7 range (0.39 predicted vs 0.50 actual), which makes it a bit cautious.
- Year-level consistency is moderate: at r=3 the theory-cutoff model is cheaper than persistence in 6 of 10 years and dearer in 1 (three years have no or almost no positives, so ties). The total saving is partly driven by a few years (2014, 2020, 2022).
- The OVX variant is cheaper at r=1, 2, 3, 10 but dearer at r=5: not consistent, so it stays a variant.
- Higher r means more alerts and higher recall, lower precision (r=3: recall 0.71, precision 0.53, alert on 28% of days; r=10: recall 0.94, alert on 61% of days).

**Open decision:** the headline r must be chosen and justified before the test set is opened.

**Be able to explain**
1. Why PR-AUC alone cannot show the benefit of a calibrated model, and the cost function FP + r * FN.
2. Where p > 1/(1+r) comes from: alert when the expected cost of not alerting (p * r) exceeds the expected cost of alerting (1 - p).
3. Why the cutoff is chosen only on earlier years, and why that tuning is noisy here.
4. What calibration means, and how the calibration table supports the theory cutoff.
5. The recall-precision trade-off as r grows.

---

## Step 14: amendment to the lock and last pre-declared round (written before any code was run)

**Why the lock is reopened:** external feedback suggested two new candidate models and one new, forward-looking source. The test set has not been opened, so the lock can be amended, but only through one pre-declared round, written down here first. After this round the model is locked for good, whatever the result.

**Items**
1. **HAR regression to probability.** Ridge regression (alpha = 1, standardized inputs) of log forward volatility on log 1-day, 5-day and 20-day realized volatility (1-day = |r_t| * sqrt(252)). Probability of a high-volatility label: p = 1 - Phi((ln thr - yhat) / sigma), where thr is the fold's label threshold and sigma is the residual standard deviation on the fold's training rows. Uses the continuous target instead of the yes/no label.
2. **GARCH(1,1) benchmark.** Constant-mean GARCH(1,1) with normal errors on daily log returns (in percent), fitted on each fold's training rows, then run forward over the validation year with the parameters fixed (the filter only uses past returns). Its 10-day variance forecast gives yhat = log of the forecast annualised 10-day volatility; converted to a probability as in item 1, with sigma from training-fold residuals of log realized forward volatility minus yhat. Reported as the finance benchmark whatever the result.
3. **US scheduled events.** Three flags, added to the four price features in the locked log logistic model: a scheduled FOMC decision, a US CPI release, or a US employment report falls within trading days t+1 to t+10. Dates from the Federal Reserve and BLS websites, stored in `data/events.csv`. Unscheduled FOMC meetings are excluded, since they are not known in advance.

**Decision rule (fixed in advance).** An item replaces the locked model only if, compared with it, it (1) beats it on both fold-mean and pooled overall PR-AUC, (2) wins at least 5 of 7 scorable folds, (3) does not lower the pooled onset PR-AUC, and (4) does not raise the expected cost at r = 4 (theory cutoff 1/(1+r) = 0.20, 2014-2023). Brier score is reported for all.

**Cost ratio:** r = 4 chosen as the headline: with about 20% positives, "always alert" and "never alert" then cost the same (0.8 * 1 = 0.2 * 4), so any saving comes from timing alone.

**Data added:** `data/events.csv` (582 rows): scheduled FOMC decision days from the Federal Reserve's meeting calendars (unscheduled meetings, conference calls and notation votes excluded; the cancelled March 2020 meeting kept, since it was scheduled), and CPI and employment-report release dates from the BLS release archives, 2009-2026. Checks: 8 FOMC, 12 CPI and 12 employment dates per year (11 in 2025, when one release was cancelled in the government shutdown), no weekend dates, 2025-2026 dates match FRED's release calendar. Caveat: in the 2013 and 2025 shutdowns some releases were moved at short notice; the actual dates are used. `arch` added to `requirements.txt`.

**Results** (2014-2023; cost at r = 4 with the theory cutoff 0.20; persistence: fold mean 0.431, pooled 0.614, cost 36.4)

| Model | Fold mean | Pooled | Onset pooled | Brier | Cost r=4 /100 days | Fold wins | Adopt? |
|---|---|---|---|---|---|---|---|
| Locked: LR log, price only | 0.438 | 0.632 | 0.370 | 0.116 | 34.8 | | |
| 1. HAR regression to probability | 0.426 | 0.624 | 0.364 | 0.118 | 34.8 | 3/7 | No (fails 1-4) |
| 2. GARCH(1,1) to probability | 0.410 | 0.610 | 0.305 | 0.121 | 35.3 | 2/7 | No (fails 1-4) |
| 3. Locked + scheduled events | **0.469** | **0.651** | 0.374 | **0.113** | 35.4 | **6/7** | **No (passes 1-3, fails 4)** |

**Findings**
- **The locked model stays.** No item passes all four parts of the rule. This round is closed and the model is locked for good.
- **Scheduled events** give the largest ranking gain of anything tested (+0.031 fold mean, +0.019 pooled, 6 of 7 years, better Brier), and the effect makes sense: forward volatility averages 0.119 when an FOMC decision is in the next 10 days vs 0.108 otherwise. But the expected cost at r = 4 is slightly higher (35.4 vs 34.8 per 100 days), so under the pre-declared rule it is **not adopted**. It is reported as the strongest secondary finding. Changing the rule after seeing this would be exactly the selection bias the rule exists to prevent. It also collapses in 2016 (0.151 to 0.052).
- **HAR regression** ties the locked model (cost 34.8 vs 34.8) but ranks slightly worse. Using the continuous target does not add information here. The 20-day term dominates (coefficient about 0.20 vs 0.01 for 5-day and about 0 for 1-day), and the training R² is only about 0.3.
- **GARCH(1,1)** is the weakest: persistence alpha + beta = 0.99 (volatility shocks die out very slowly), but it **over-predicts** volatility: the mean training residual is about -0.10 in logs (realized is about 10% below forecast), so its probabilities are too high (predicted 0.39 vs actual 0.25 in the 0.3-0.5 bin). The locked logistic model ties or beats the finance benchmark, which supports "recent volatility contains nearly all the signal".
- **At the headline r = 4 the cost gain over persistence is small:** 34.8 vs 36.4 per 100 days (about 4%), smaller than at r = 3 (18%) or r = 5 (11%). The bootstrap interval in week 2 must show whether this is distinguishable from zero.

**Be able to explain**
1. What HAR is, and how a regression prediction plus a residual spread becomes a probability.
2. What GARCH(1,1) says (omega, alpha, beta), what alpha + beta near 1 means, and why its probabilities are too high here.
3. Why scheduled events are genuinely new information (known in advance), and why they were still not adopted.
4. Why a pre-declared rule must be kept even when one part narrowly fails.

---

## Step 15: bootstrap confidence interval for the cost result (method written before running)

- Daily cost difference d_t = cost(persistence, tuned cutoff) - cost(locked model, theory cutoff 0.20) at r = 4, over all 2014-2023 out-of-fold days. Positive = the model is cheaper. Cutoffs exactly as in step 13 (persistence: chosen on earlier years; model: 1/(1+r)).
- Moving block bootstrap of d_t, 10,000 resamples, seed 42. Block lengths 10 (the label overlap), 20, 60 (volatility regimes last months) and 250 days (about one year). 95% percentile interval of the mean saving per 100 days, and the share of resamples with no saving.
- Headline: r = 4, block 60. Other r values are shown for context only.
- Limitation: the cutoffs are held fixed, so the uncertainty from choosing the persistence cutoff is not included.

**Results** (2,589 validation days; the two strategies differ on only 123 days: model cheaper on 56, dearer on 67)

| Block (days) | Saving /100 days | 95% interval | Share with no saving |
|---|---|---|---|
| 1 (naive, contrast only) | 1.66 | -0.23 to 3.67 | 0.05 |
| 10 | 1.66 | -1.39 to 5.21 | 0.16 |
| 20 | 1.66 | -1.54 to 5.52 | 0.18 |
| **60 (headline)** | **1.66** | **-1.89 to 6.37** | **0.24** |
| 250 | 1.66 | -2.05 to 6.88 | 0.25 |

Context, block 60:

| r | Persistence | Model | Saving | 95% interval | Share with no saving |
|---|---|---|---|---|---|
| 1 | 20.3 | 17.3 | 3.0 | 0.2 to 7.5 | 0.02 |
| 2 | 28.4 | 25.3 | 3.1 | -1.2 to 10.0 | 0.11 |
| 3 | 38.5 | 31.4 | 7.1 | -0.3 to 17.6 | 0.03 |
| 4 | 36.4 | 34.8 | 1.7 | -1.9 to 6.4 | 0.24 |
| 5 | 41.4 | 36.9 | 4.5 | -0.9 to 11.7 | 0.06 |
| 10 | 65.9 | 53.2 | 12.8 | -1.4 to 31.2 | 0.04 |

Saving at r = 4 by year (cost units): 2014 +30, 2015 +24, 2016 +6, 2017 0, 2018 -1, 2019 -3, 2020 +10, 2021 -17, 2022 -10, 2023 +4.

**Findings**
- **At the headline r = 4 the saving is not statistically distinguishable from zero:** 1.7 per 100 days, 95% interval -1.9 to 6.4 (block 60); about a quarter of resamples show no saving. The pre-declared headline is reported as it is.
- The point estimate is positive at every r, and at r = 1, 3, 5 and 10 only 2-6% of resamples show no saving, but only r = 1 has an interval that excludes zero. So the honest summary is: **consistently cheaper, but not significantly so at our sample size**.
- The interval widens as the blocks grow (block 1: -0.2 to 3.7; block 60: -1.9 to 6.4). Treating days as independent would have overstated the evidence, which is why blocks are needed.
- r = 4 is the weakest point partly because persistence happened to do well there: its tuned cost at r = 4 (36.4) is lower than at r = 3 (38.5), which should not happen in expectation and reflects how noisy its cutoff tuning is.
- The saving comes from the 2014-2015 oil shock (+54) and 2020 (+10), and is partly given back in 2021-2022 (-27). Only about 5% of days (123) are decided differently by the two strategies.

**Be able to explain**
1. Why a block bootstrap and not a plain bootstrap (overlapping targets, volatility clustering).
2. How to read the interval and the share with no saving.
3. Why "consistent across r, but not significant at r = 4" is the honest conclusion, and why r was not switched after seeing this.
4. Why only 123 days decide the comparison, and what that means for statistical power.

---

## Note: why PCA is not used in the model

PCA was in the original plan as a G10 currency factor (PC1 = broad USD strength, PC2 = regional/Nordic factor, fit on training returns of EUR, GBP, JPY, SEK). It was not run, for four reasons:

1. **The feature search is closed.** Steps 12f and 14 were pre-declared final rounds. Adding a PCA factor now would be one more test on the same seven folds, with the multiple-testing problem that the closing rule exists to prevent.
2. **The closest test already failed.** Step 12d added SEK and EUR volatility and the NOK-SEK spread directly. They lowered the score (0.405-0.424 vs 0.438) and collapsed on 2014 onsets. A PCA factor built from the same currencies would carry similar information.
3. **There is nothing to reduce.** PCA helps when there are many correlated inputs relative to the number of observations. The locked model has four features and about 2,000+ training rows per fold. Regularisation (C was tuned) already handles the remaining correlation between `vol_5d` and `vol_20d`.
4. **PCA ignores the target.** It keeps the directions with the most variance in the inputs, not the ones that best predict the label, so the first components are not guaranteed to be the useful ones. Lasso, by contrast, uses the target: it was used to check which features survive (mostly only the volatility terms), which answers the selection question directly.

**PCA vs lasso, in one line each:** PCA is unsupervised: it builds new combined features from the inputs alone. Lasso is supervised: it shrinks the coefficients of the original features and sets the weak ones to zero, using the target.

**Where PCA could still be used, without touching the model:** as a descriptive check on the training block (2010-2018), to show how one-dimensional the volatility information is. For example, PCA on the standardised volatility measures (5d, 20d, 60d, Parkinson, ATR) and how much variance PC1 explains. This would support the conclusion that "recent volatility is essentially one signal", and would not be a new model test.

---

## Step 16 (exploratory, not pre-declared): longer history and a trailing threshold

Run as a quick check at the author's request, outside the notebook (scratch script). Counted as further tries on the same folds; nothing adopted. Data: FRED `DEXNOUS` (Federal Reserve noon New York USD/NOK rate, daily from 1971), used alone so all variants share one source. Locked model (log logistic, 4 price features). Validation 2014-2023, same purged yearly folds.

**Data note:** DEXNOUS daily returns correlate 0.21 with Yahoo `NOK=X` returns on the same date but 0.77 with Yahoo's return dated one day later, so Yahoo's timestamps appear to lag by about a day. This makes our Yahoo-based features slightly stale, not leaky. On DEXNOUS both persistence and the model score lower than on Yahoo (fold mean 0.378 / 0.405 vs 0.431 / 0.438).

**A. More history before 2010 (same label for all rows: cutoff from 2010+ training data)**

| Training from | Model fold mean | Persistence | Model pooled | Persistence pooled | Years better | Brier |
|---|---|---|---|---|---|---|
| 2010 | 0.405 | 0.378 | 0.524 | 0.511 | 4/7 | 0.134 |
| 2000 | 0.382 | 0.378 | 0.527 | 0.511 | 5/7 | 0.134 |
| 1993 | 0.381 | 0.378 | 0.529 | 0.511 | 5/7 | 0.135 |
| 1971 | 0.383 | 0.378 | 0.519 | 0.511 | 4/7 | 0.137 |

More history does not help: the fold mean falls, the pooled score moves by less than 0.01, Brier is unchanged or worse. (A first version that let the cutoff change with the training start was discarded: it changes the label, so scores are not comparable.)

**A2. More validation years (training from 1993, validating 1998-2023, cutoff from each fold's training data):** 23 scored years. Model 0.404 vs persistence 0.399 fold mean; pooled 0.569 vs 0.578; model better in 14 of 23 years. Includes 2008 (0.844 vs 0.855) and 2009 (0.914 vs 0.912). The tie between the model and persistence holds over 23 years, not just 7.

**B. Trailing threshold (label: forward vol >= 80th percentile of forward vol over the 1000 days ending at t-10; features divided by that threshold; persistence = 20d vol / threshold).** Truncation check passed. Positive share 2014-2023: 0.267.

| Training from | Model fold mean | Persistence | Model pooled | Persistence pooled | Years better |
|---|---|---|---|---|---|
| 2010 | 0.483 | 0.450 | 0.594 | 0.632 | 6/7 |
| 1993 | 0.463 | 0.450 | 0.640 | 0.632 | 6/7 |

This is a different question ("high compared with the last four years" instead of "high in absolute terms"), so its scores cannot be compared with the main results. Within it, the model beats persistence on the fold mean in 6 of 7 years, but the pooled score disagrees for the 2010 start. Not adopted: changing the target after seeing results would reopen the whole design.

**Step 16 update (added to the notebook):** the 23-year validation, the training-history comparison and a 2008 close-up are now a notebook section ("Robustness: 23 validation years with a longer USD/NOK history"); `src/data.py` downloads `DEXNOUS` as its own raw file (`data/raw/dexnous.parquet`). The trailing-threshold test stays in BUILD_LOG only.

**2008-2009 in detail:** PR-AUC 0.844 (2008) and 0.914 (2009) look excellent but the base rate was very high: the 2008 fold's cutoff came from calm 1993-2007 data (0.1199), so 69% of 2008 days and 83% of 2009 days were labelled high-volatility (no-skill 0.687 and 0.829). Lift over no-skill: +0.157 and +0.084, the same as persistence (0.855, 0.912). The probability dipped below the r = 4 cutoff (0.20) on 18 days (15 Jul - 7 Aug 2008), when 56% of those days were already labelled high; from 8 Aug 2008 to June 2009 it was above 0.20 every day (0.42 on 15 Sep, the Lehman day; monthly average 0.79 in October and November). Conclusion: the model tracked the crisis and was on alert before Lehman, but it reacted to rising volatility rather than anticipating it.

**Be able to explain**
1. Why a high PR-AUC in a crisis year can mostly be the base rate, and why lift over no-skill is the fairer number.
2. Why more training history did not help (drift) but more validation years did (evidence).
3. Why the model reacts to a crisis instead of predicting it (its inputs are recent volatility).

---

## Step 17: horizon sensitivity (plan written before running)

- **Question:** does the main conclusion (the locked model ties or slightly beats persistence, and is cheaper at r = 4) hold for other forecast horizons?
- **Horizons:** H = 5, 10, 15, 21 trading days (21 = about one month). H = 10 is the reference and must reproduce the step 13 numbers.
- **What changes with H:** the target (forward volatility over H days), the 80th-percentile label in each fold, and the purge gap (= H).
- **What stays fixed:** the four features, the locked log logistic model, yearly folds 2014-2023 (2012-2013 only as history for the persistence cutoff), persistence = 20-day volatility, r = 4 with the theory cutoff 0.20 for the model and a cutoff tuned on earlier years for persistence.
- **Reported for each H:** positive share, no-skill, PR-AUC fold mean and pooled for model and persistence, years where the model is better, Brier, cost per 100 days at r = 4 for both.
- **Rule:** H = 10 stays the headline whatever the result. This is a robustness check, not a selection of the best horizon. Longer horizons have smoother targets, so higher scores there would not mean a better model.

**Results** (validation 2014-2023; a year is scored if it has at least 10 high-vol days)

| H | Positive share | No-skill (mean) | Model mean | Persistence mean | Model pooled | Persistence pooled | Years model better | Brier | Cost model r=4 | Cost persistence r=4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 0.206 | 0.254 | 0.336 | 0.320 | 0.509 | 0.492 | 7/8 | 0.134 | 44.6 | 47.2 |
| 10 | 0.210 | 0.300 | 0.438 | 0.431 | 0.632 | 0.614 | 4/7 | 0.116 | 34.8 | 36.4 |
| 15 | 0.192 | 0.318 | 0.422 | 0.428 | 0.628 | 0.611 | 1/6 | 0.107 | 33.3 | 40.7 |
| 21 | 0.197 | 0.326 | 0.415 | 0.422 | 0.639 | 0.614 | 1/6 | 0.108 | 33.0 | 41.0 |

H = 10 reproduces the locked results exactly (checked in the notebook with asserts).

**Findings**
- The main conclusion holds at every horizon: on ranking the model and persistence are within about 0.016 of each other, and the model is cheaper at r = 4 at every horizon (saving 2.6, 1.7, 7.4 and 8.0 per 100 days for H = 5, 10, 15, 21). The cost saving was only bootstrapped for H = 10.
- At H = 5 the model is ahead of persistence in 7 of 8 years (mean 0.336 vs 0.320). At H = 15 and 21 persistence is slightly ahead per year (1 of 6 years for the model) but the model is ahead pooled. A plausible reading: the 5-day volatility and the ratio help most for short horizons, while 20-day volatility (persistence) already summarises the slower signal for longer ones.
- Longer horizons are not simply easier: the mean PR-AUC is highest at H = 10, and the lift over no-skill is largest at H = 10 (+0.138, against +0.082, +0.105, +0.089). Brier falls with H (smoother target). 2021 drops out of the scored years at H = 15 and 21 (fewer than 10 high-vol days).
- Per the plan, H = 10 stays the headline; nothing is selected from this table.

---

## Step 18: independent confirmation test for scheduled events (rule written before running)

**Why:** scheduled US events (step 14) improved ranking in 6 of 7 years but failed the pre-declared cost criterion at r = 4. Changing r after seeing that would be selection bias. Instead, test the same feature on years that were never used to judge it.

**Setup (fixed now, before any run):**
- Data: FRED `DEXNOUS` (as in step 16), so the years 1999-2013 are available and independent of the 2014-2023 years where events were judged.
- Event dates: scheduled FOMC decisions (Federal Reserve historical calendars) and CPI and employment-report release dates (BLS archives), extended back to February 1994, which is where the BLS archives start. Same three flags as step 14: event within the next 10 business days.
- Models: the locked model (log logistic, 4 price features) vs the same plus the three event flags. Same 10-day purge, label cutoff recomputed in each fold, training from 1 March 1994 (first date with all three calendars), validation every year 1999-2013 (scored if at least 10 high-vol days).

**Decision rule (fixed now):** scheduled events count as **confirmed** only if, on 1999-2013, all hold:
1. fold-mean and pooled PR-AUC both higher than the locked model;
2. better in more than half of the scored years;
3. expected cost at r = 4 (theory cutoff 0.20) not higher.

Costs at r = 3 and r = 5 are reported alongside but are not part of the rule.

**What follows:** if confirmed, the author may choose to make the events model the headline before the test set is opened (it would then be the model evaluated on the test set). If not confirmed, the locked model stays and events remain a secondary finding. The test set (2024 onward) is not touched in either case.

**Data added:** `data/events.csv` extended back to February 1994 (FOMC: Federal Reserve historical calendars; CPI and employment report: BLS release archives, which start in February 1994). Rows from 2009 onward are unchanged (checked). 8 FOMC and 12 CPI and 12 employment dates per year (1994 starts in February; 2003 has 9 FOMC entries because the Fed's page lists both 15 and 16 September; February 1996 has two CPI releases because of the 1995-96 government shutdown). All earlier notebook outputs are unchanged after the extension.

**Context, 2014-2023 (step 14 data, theory cutoff 1/(1+r)):** events are cheaper than the locked model at r = 1, 2, 3 (by 1.0, 0.6, 1.3 per 100 days) and dearer at r = 4, 5, 10 (by 0.6, 2.8, 3.9). At low cutoffs they miss more high-volatility days (r = 5: 94 vs 77; r = 10: 48 vs 31).

**Results, 1999-2013 (15 scored years, FRED series)**

| | Fold mean | Pooled | Brier | Cost r=3 | Cost r=4 | Cost r=5 |
|---|---|---|---|---|---|---|
| Locked model | 0.403 | 0.604 | 0.186 | 52.73 | **58.78** | 62.59 |
| + scheduled events | 0.409 | 0.606 | 0.185 | 52.15 | 58.83 | 62.43 |

Rule: (1) both PR-AUC measures higher: yes; (2) better in more than half of the years: yes (9 of 15); (3) cost at r = 4 not higher: **no** (58.83 vs 58.78). **Not confirmed.** The locked model stays.

**Findings**
- On independent years the gain from scheduled events shrinks from +0.031 (2014-2023, where it was found) to +0.006 fold mean and +0.002 pooled. That is the winner's curse in action: part of the original gain was luck from being the best of many tries.
- The cost difference is essentially zero at every r here (r = 3: -0.58, r = 4: +0.05, r = 5: -0.16 per 100 days). The events flags do not make alert decisions meaningfully cheaper or dearer.
- The volatility effect around events is smaller in 1994-2013 (FOMC in the window: 0.110 vs 0.106 average forward vol) than in 2010-2023 (0.119 vs 0.108).
- Conclusion: scheduled events carry a small, real-looking ranking signal, but too small to matter. They stay a secondary finding.

---

## Step 19: ablation and sensitivity round (plan written before running)

External feedback pointed out two weak spots in the claims. This round tests them. It is a **baseline ablation and a sensitivity check, not a new candidate**: the locked model does not change and the feature search stays closed.

**A. Calibrated persistence (ablation).** The report says the model's value is calibration, not ranking. But persistence was compared using a tuned cutoff and the model using the theory cutoff 1/(1+r), so the two explanations are mixed. Here: logistic regression on log(20-day volatility) **only**, same folds, same label, same theory cutoff.
- Reported: PR-AUC (mean and pooled), Brier, cost per 100 days at r = 1, 2, 3, 4, 5, 10 for the one-feature model, the locked model and tuned persistence; block-bootstrap (60-day blocks, 10,000 resamples, seed 42) interval of the cost difference between the locked model and the one-feature model at each r.
- Interpretation fixed in advance: if the locked model's saving over the one-feature model at r = 4 has a bootstrap interval that includes zero, the report says the extra three features add nothing measurable and the value comes from calibrating recent volatility. If the interval excludes zero in the locked model's favour, the extra features earn their place. No model is changed either way.

**B. Label-cutoff sensitivity.** Locked model vs persistence only, H = 10, label cutoff at the 75th and the 85th percentile of training forward volatility instead of the 80th (everything else unchanged; the 80th percentile row must reproduce the locked results). Reported at r = 4, with r = 3 and r = 5: positive share, no-skill, PR-AUC mean and pooled, years where the model is better, Brier, cost of model (theory cutoff) and persistence (tuned cutoff). Question: does "ties on ranking, cheaper on cost" still hold? The 80th percentile stays the headline.

H = 20 is not run separately: H = 21 was run in step 17.

**Results A: calibrated persistence (2014-2023, 2012-2013 as history; theory cutoff 1/(1+r))**

| | PR-AUC mean | PR-AUC pooled | Brier |
|---|---|---|---|
| Persistence (20d vol) | 0.431 | 0.614 | |
| One-feature logistic (log 20d vol) | 0.431 | 0.626 | 0.116 |
| Locked model (4 features) | 0.438 | 0.632 | 0.116 |

Cost per 100 days:

| | r=1 | r=2 | r=3 | r=4 | r=5 | r=10 |
|---|---|---|---|---|---|---|
| Persistence (tuned cutoff) | 20.3 | 28.4 | 38.5 | 36.4 | 41.4 | 65.9 |
| One-feature logistic (theory cutoff) | 17.8 | 25.3 | 30.5 | 34.3 | 36.3 | 52.7 |
| Locked model (theory cutoff) | 17.3 | 25.3 | 31.4 | 34.8 | 36.9 | 53.2 |

Saving of the locked model over the one-feature model (60-day block bootstrap): r=1 +0.50 (-0.39 to 1.47), r=2 0.00, r=3 -0.85 (-2.09 to 0.19), r=4 **-0.50 (-2.32 to 1.16)**, r=5 -0.54, r=10 -0.42; **no interval excludes zero**. By the rule fixed in advance: the three extra features add nothing measurable.
One-feature model vs tuned persistence: saving +2.47, +3.05, +7.96, **+2.16 (-1.85 to 7.61)** at r=4, +5.06, +13.17 per 100 days at r=1,2,3,4,5,10; only r=3 has an interval above zero.

**Findings A**
- Calibration is the value, as suspected. A logistic regression on log 20-day volatility alone has the same Brier score (0.116), almost the same calibration table, and is as cheap as the locked model at every r (slightly cheaper from r=3 upward, within noise). The cost saving over persistence comes from converting 20-day volatility into a calibrated probability and using the theory cutoff, not from the other three features.
- This sharpens the earlier claim: the locked model's extra features (5-day volatility, the ratio, the 5-day return) earn their place only through a +0.007 gain in mean PR-AUC, which is noise-level. The locked model stays (the lock was made before this ablation and the difference is not significant either way), but the honest description is "a calibrated 20-day-volatility model".

**Results B: label cutoff sensitivity (H = 10; model with theory cutoff, persistence with tuned cutoff)**

| | 75th | **80th (locked)** | 85th |
|---|---|---|---|
| Positive share | 0.252 | 0.210 | 0.155 |
| No-skill (mean) | 0.356 | 0.300 | 0.221 |
| PR-AUC mean: model / persistence | 0.492 / 0.484 | 0.438 / 0.431 | 0.343 / 0.332 |
| PR-AUC pooled: model / persistence | 0.702 / 0.674 | 0.632 / 0.614 | 0.543 / 0.524 |
| Years model better | 6/7 | 4/7 | 6/7 |
| Brier | 0.125 | 0.116 | 0.097 |
| Cost r=3: model / persistence | 31.9 / 35.1 | 31.4 / 38.5 | 28.5 / 31.6 |
| Cost r=4: model / persistence | 36.7 / 40.5 | 34.8 / 36.4 | 31.8 / 38.1 |
| Cost r=5: model / persistence | 42.4 / 45.9 | 36.8 / 41.4 | 34.5 / 42.1 |

The 80th percentile row reproduces the locked results exactly (asserts in the notebook).

**Findings B:** the conclusion holds at both other cutoffs: the model is slightly ahead of persistence on ranking (+0.008 and +0.010 mean, +0.028 and +0.019 pooled) and cheaper at r = 3, 4 and 5. The cost saving at r = 4 is larger at the 75th and 85th percentile (3.8 and 6.3) than at the 80th (1.7), so r = 4 on the 80th percentile is, if anything, the least favourable of the three for the model; the headline was not chosen for its result. Not bootstrapped.

---

## Step 20: final report phase, Part 1: tuned models and feature sets (plan written before running)

**Why:** after discussing the findings with the course professor, the final report focuses on a few well-chosen models, tuned properly, instead of the long feature search. This step is written into `notebooks/03_models.ipynb` (AI-written, disclosed in the report). The test set (2024 onward) stays unopened.

**Decision made before running: headline cost ratio r = 3** (theory cutoff 1/(1+3) = 0.25). This replaces r = 4 as the headline. Honest record of why: r = 3 was chosen after seeing 2014-2023 results, in which scheduled events were cheaper at r <= 3 and dearer at r >= 4 (step 18 context); it was agreed with the professor, and the test set was not used. r = 4 and r = 1, 2, 5, 10 stay as sensitivity tables. The report must say that r = 3 was fixed after seeing validation results. Step 18 check at r = 3 on 1999-2013: events cost 52.15 vs 52.73 for the locked model (-0.58 per 100 days), so the cheaper-at-r=3 pattern appeared again but is tiny.

**Models (4 families):**
1. Logistic regression, L2 (the locked model; tune C only).
2. Random forest.
3. SVM with RBF kernel, probabilities from Platt calibration (needed for the cost rule).
4. Gradient boosting (`HistGradientBoostingClassifier`).

**Feature sets (each model run on both, so model effect and feature effect can be separated):**
- **Price-only:** the locked four features (log 5d vol, log 20d vol, vol ratio, 5d return).
- **Price + OVX + events:** the four price features + OVX level features from step 12e (log OVX level, OVX relative to its 60-day average) + the three scheduled-event flags from step 14 (FOMC, CPI, payrolls within the next 10 business days).

That is 4 models x 2 feature sets = 8 arms. Both extras previously failed confirmation (events: step 18; OVX: step 12e), so the report must state that they are revisited, and that the number of configurations tried is part of the evidence.

**Tuning rules (fixed now):**
- Only the purged walk-forward folds are used (same years, same 10-day purge, label cutoff recomputed per fold, folds scored only with >= 10 positives). Test set untouched.
- Small grids, listed in the notebook before running. Number of configurations per arm is reported.
- The one-standard-error rule (Lecture 7) picks the simplest configuration within one standard error of the best fold-mean PR-AUC. Complexity order within each family is fixed in the notebook before running.
- Hyperparameters are chosen on fold-mean PR-AUC; cost and Brier are reported but are not tuning targets.
- To limit selection bias from tuning and scoring on the same folds, the final adoption comparison is made on the tuned arm vs the locked model using the block bootstrap (60-day blocks, 10,000 resamples, seed 42) of the cost difference at r = 3.

**Reported for every arm:** PR-AUC fold mean and pooled, onset PR-AUC, years better than persistence, Brier, cost per 100 days at r = 3 (headline), 1, 2, 4, 5, 10 with the theory cutoff, calibration table, tuned hyperparameters, and training vs validation gap.

**Adoption rule (fixed now):** the locked logistic stays the final model unless another arm (1) has higher fold-mean and pooled PR-AUC, (2) has cost at r = 3 lower, with a block-bootstrap interval of the saving that excludes zero, and (3) is better than the locked model in more than half of the scored years. If none passes, the final model stays the locked logistic and the result "tuning did not beat the simple model" is reported as the finding.

**What follows:** Part 2 (step 21) uses only the final model. If the final model includes OVX, Part 2 uses its price-and-events part only, because OVX is oil-specific; this will be written down before step 21 runs.

## Step 21: final report phase, Part 2: other currency pairs (plan written before running)

**Question:** the features are only volatility features, so the method should work on other pairs. **Design (headline A):** refit the final model per pair with the same recipe: own 80th-percentile label cutoff from 2010-2018 training data, own purged walk-forward folds 2014-2023, own persistence baseline and cost at r = 3 (and r = 4). Pairs from Yahoo Finance: EURUSD=X, GBPUSD=X, JPY=X (USD/JPY), AUDUSD=X, CAD=X (USD/CAD), CHF=X (USD/CHF) and SEK=X (USD/SEK). Written into `notebooks/04_pairs.ipynb`. Only the final model from step 20 is tested; no tuning per pair. Test set (2024 onward) stays unopened for every pair. The frozen-transfer design (train on USD/NOK, apply unchanged) may be added as a secondary check.

### Step 20a: Model 1, logistic regression (`notebooks/03_models.ipynb`)

**Built:** shared code moved into `src/` (`features.py`, `models.py`, `validation.py`, `evaluation.py`) so the notebook stays readable. The locked model and persistence reproduce the `02_feature_search.ipynb` results exactly (asserts in the notebook). Grid: C in {0.01, 0.03, 0.1, 0.3, 1, 3, 10}, one-SE rule, both feature sets, headline r = 3.

| Fold-mean PR-AUC by C | 0.01 | 0.1 | 1 | 10 |
|---|---|---|---|---|
| price only | 0.436 | 0.439 | 0.438 | 0.437 |
| price + OVX + events | 0.481 | 0.491 | 0.495 | 0.497 |

One-SE rule picks C = 0.01 for both (the SE of about 0.106 is as large as the spread, so the rule always chooses the simplest setting; applied as declared).

| | PR-AUC mean | pooled | Brier | Cost r=3 | r=4 | r=5 |
|---|---|---|---|---|---|---|
| Persistence (tuned cutoff) | 0.431 | | | 38.5 | 36.4 | 41.4 |
| Locked (price only, C=1) | 0.438 | 0.632 | 0.116 | 31.4 | 34.8 | 36.8 |
| Logistic, price only, C=0.01 | 0.436 | 0.634 | 0.121 | 31.2 | 34.4 | 39.6 |
| Logistic, price + OVX + events, C=0.01 | 0.481 | 0.654 | 0.114 | 29.8 | 37.0 | 41.7 |

**Adoption rule against the locked model (r = 3):** tuned price-only fails all three. Price + OVX + events passes criteria 1 (mean and pooled PR-AUC higher) and 3 (better in 6 of 7 years) but fails criterion 2: saving 1.58 per 100 days, 60-day block-bootstrap interval -4.09 to 7.49. **Locked logistic stays.** The extended arm is dearer than the locked model at r = 4 and r = 5.

**Where the extended arm gains:** +0.097 (2014), +0.100 (2021), +0.154 (2023); about even in 2015, 2020, 2022; -0.105 in 2016 (0.046 against 0.038 no-skill).

**Be able to explain:** why C does not matter on four smooth features (the model is already simple, so a weaker penalty changes little); why the one-SE rule is uninformative when between-year variation dominates; why a higher PR-AUC does not automatically mean a lower cost (cost depends on the probabilities near the cutoff, which differ with r); why the extended arm is not adopted (rule fixed in advance, interval includes zero).

**Status:** done, awaiting the author's review before Model 2 (random forest).

### Step 20b: Model 2, random forest (`notebooks/03_models.ipynb`)

**Grid (declared before running):** 300 trees, `max_features = sqrt`, no class weights; `max_depth` in {3, 6, none} x `min_samples_leaf` in {100, 50, 20, 5} = 12 settings per feature set; simplest first (shallower, then larger leaf); one-SE rule; both feature sets. Added `random_forest_model` to `src/models.py` and fixed `one_se_choice` to accept tuple settings.

| | PR-AUC mean | pooled | Brier | Cost r=3 | r=4 | r=5 |
|---|---|---|---|---|---|---|
| Locked logistic | 0.438 | 0.632 | 0.116 | 31.4 | 34.8 | 36.8 |
| Forest, price only (depth 3, leaf 100) | 0.406 | 0.548 | 0.120 | 30.3 | 33.8 | 38.2 |
| Forest, price + OVX + events (depth 3, leaf 100) | 0.426 | 0.549 | 0.121 | 29.6 | 34.0 | 39.7 |

Best mean PR-AUC over the 24 settings: 0.424 (price only, depth none, leaf 50) and 0.434 (extended, depth 6, leaf 100); both below the locked model. Range over all settings 0.401 to 0.434.

**Adoption rule (r = 3):** both forests fail all three criteria. Cost savings 1.12 (interval -0.7 to 3.2) and 1.82 (-1.7 to 5.8): both include zero. Better than the locked model in 3 of 7 and 2 of 7 years. **Locked logistic stays.**

**Why the forest is worse:** 2020. PR-AUC 0.571 and 0.587 against 0.756 for the locked model (no-skill 0.488). In 2020 the 20-day volatility peaked at 0.452 against a training maximum of 0.234, and 8.5% of 2020 days were above the training maximum. Trees predict averages of training days and cannot go beyond them: no forest prediction exceeds 0.7. In 2015 and 2023 the forest is on par with the logistic (0.585 vs 0.569, 0.366 vs 0.363, price only). Most flexible settings (leaf 5, no depth limit) are worst (0.401, Brier 0.128): bias-variance, Lecture 6.

**Be able to explain:** why trees cannot extrapolate (structural-break limitation from the project description); why overlapping labels make flexible models memorise noise; why forests need no log or scaling; why a lower cost at r = 3 alone is not enough (dearer at r = 1 and r >= 5, interval includes zero).

**Status:** done, awaiting review before Model 3 (SVM).

### Step 20c: random forest, round 2 (plan written before running)

**Why:** round 1 (step 20b) tuned `max_depth` x `min_samples_leaf` with `max_features = sqrt` held fixed. `max_features` is the setting that makes a random forest different from plain bagging (it controls how alike the trees are), and it was never varied. External feedback pointed this out; this round closes the gap. It is a second tuning round after seeing round 1, so the total number of forest settings tried is counted and reported.

**Round 2 grid (depth unlimited, 300 trees, no class weights):**
- price only: `max_features` in {1, 2, 3, 4} x `min_samples_leaf` in {200, 100, 50}
- price + OVX + events: `max_features` in {1, 3, 5, 9} x `min_samples_leaf` in {200, 100, 50}
- plus one reference row per feature set: the Lecture 10 default (`max_features = sqrt`, leaf 1, depth unlimited), not eligible for selection.
- Simplest first (for the one-SE rule): larger leaf first, then fewer `max_features`.

**Stage 2:** `max_samples` (share of rows each tree sees) in {0.3, 0.6, 1.0}, tried only on the round 2 one-SE winner of each feature set; simplest first = 0.3, 0.6, 1.0.

**Selection and adoption:** the plain one-SE rule as declared in step 20 decides. Adoption rule against the locked logistic is unchanged (mean and pooled PR-AUC higher; cheaper at r = 3 with a 60-day block-bootstrap interval that excludes zero; better in more than half the scored years).

**Checks and diagnostics (added to the plan now):**
- Tree count: 100, 300 and 1000 trees on the final setting; the number of trees is not tuned, only confirmed.
- Paired diagnostic, **added after seeing that the plain one-SE rule always picked the simplest setting**: for each setting, the standard error of the per-year PR-AUC *difference* to the best setting. It is reported next to the decision rule, labelled as added afterwards, and does not change any decision. Applied to the logistic grid, round 1 and round 2.
- Near-duplicate features: correlations between `vol_5d`, `vol_20d` and `vol_ratio`, to see why `max_features` may matter.
- Out-of-bag scoring is not used: neighbouring days share 9 of 10 target days, so a day left out of a tree's bootstrap still has a near-twin inside it, and the score would be optimistic.
- Expected: 2020 cannot be fixed by any setting (volatility far above the training range), so the forest probably stays behind the logistic.

**Total forest settings after this round:** 24 (round 1) + 24 + 2 defaults + 4 (`max_samples` 0.3 and 0.6 for two feature sets) = 54.

### Step 20c results: random forest, round 2 (`notebooks/03_models.ipynb`, Model 2b)

**Round 2 grid ran as declared** (depth unlimited, 300 trees): price only `max_features` {1, 2, 3, 4} x leaf {200, 100, 50}; extended `max_features` {1, 3, 5, 9} x leaf {200, 100, 50}; Lecture 10 default as reference; stage 2 `max_samples` {0.3, 0.6, 1.0} on the one-SE winner. Total forest settings tried: 54. Switched the forest to `n_jobs=1` (results identical; multi-threading was extremely slow on this machine).

| Mean PR-AUC | price only | price + OVX + events |
|---|---|---|
| Lecture 10 default (leaf 1, sqrt) | 0.385 | 0.388 |
| Best of round 2 | 0.431 (leaf 50, mf 4) | 0.441 (leaf 50, mf 1) |
| Locked logistic | 0.438 | |

**The declared one-SE rule picked a degenerate forest:** leaf 200, `max_features` 1, `max_samples` 0.3 for both feature sets (mean PR-AUC 0.366 and 0.365, cost at r = 3 of 39.0 and 40.4, adoption fails with savings of -7.6 and -9.0). Its probabilities are one constant number per year in 2012-2015, because the first folds have only 509-1,291 training rows and a tree on 30% of them cannot be split into leaves of 200 days. The rule is kept as declared; this is a design weakness of the grid (absolute leaf size) and of the plain one-SE rule (SE about 0.1 makes almost any setting "within one SE").

**Fairness check (added, labelled as such):** the best-mean setting of round 2 for each feature set, chosen on the same folds it is scored on.

| | PR-AUC mean | pooled | Brier | Cost r=3 | r=4 | r=5 | r=10 | highest p |
|---|---|---|---|---|---|---|---|---|
| Locked logistic | 0.438 | 0.632 | 0.116 | 31.4 | 34.8 | 36.8 | 53.1 | 0.99 |
| Forest, price only (leaf 50, mf 4) | 0.431 | 0.552 | 0.119 | 30.1 | 34.2 | 38.1 | 62.9 | 0.78 |
| Forest, extended (leaf 50, mf 1) | 0.441 | 0.594 | 0.124 | 29.1 | 35.4 | 41.8 | 64.4 | 0.54 |

Adoption rule (r = 3): both fail criterion 1 (pooled PR-AUC lower) and criterion 2 (savings 1.27, interval -1.1 to 3.8; 2.32, interval -1.5 to 6.6). The extended forest passes criterion 3 (4 of 7 years). **Locked logistic stays.** 2020 PR-AUC: 0.595 and 0.644 against 0.756.

**Other findings**
- `max_features` has a small, inconsistent effect: best at 4 (plain bagging) for price features at leaf 50, best at 1 for the extended set at leaf 50 but 3 at leaf 200. The theory (near-duplicate features make trees alike) is sound but gives no clear gain here.
- Number of trees (100, 300, 1000) on the best settings: 0.429, 0.431, 0.430 (price only); 0.442, 0.441, 0.431 (extended). 300 is fine.
- Paired diagnostic (added afterwards, does not change any decision): for the extended logistic only C = 3 and 10 are within one paired SE of the best, so the paired rule would pick C = 3 instead of 0.01; for forests the paired SE is 0.003-0.025 and almost every extended-set setting is within one paired SE of the best.
- Out-of-bag scoring not used (neighbouring days share 9 of 10 target days, so the score would be optimistic).

**Be able to explain:** what `max_features` does and why it controls the correlation between trees; why more trees cannot fix that; why the one-SE rule picked a degenerate forest; why leaf size in rows interacts with the size of the training set; why out-of-bag scoring leaks with overlapping labels; why no forest setting can fix 2020.

**Status:** done, awaiting review before Model 3 (SVM).

---

## Step 20d: Model 3, support vector machine (plan written before running)

**Source:** Lecture 11 (SVM recipe and pitfalls). The tuning follows it:
1. **Scale first** (Pitfall 1): the kernel is a function of distances. Same preprocessing as the logistic model (log of the volatility columns, then `StandardScaler`), fitted inside each fold.
2. **Probabilities** (Pitfall 2): no `probability=True`. Probabilities come from `CalibratedClassifierCV(SVC(), method="sigmoid", ensemble=False)` (Platt scaling), as the lecture says since scikit-learn 1.9. This is needed because the cost rule p >= 1/(1+r) uses probabilities. Platt scaling is monotone, so ranking (PR-AUC) is the same as ranking by the SVM's signed distance. Internal calibration uses 5 contiguous folds; it only ever sees the training rows of the outer fold, but it is not purged, so a few rows near each internal boundary overlap in target days (limitation, noted).
3. **Tune C and gamma together** (Pitfall 3) on a 2D log grid and read the whole heatmap, not only the best cell.
4. Linear SVM first (lecture workflow 1, one knob), then RBF (workflow 2, C x gamma).

**Grids (the lecture's, unchanged):**
- Linear: C in {0.01, 0.1, 1, 10, 100}.
- RBF: C in {0.1, 1, 10, 100} x gamma in {0.001, 0.01, 0.1, 1} (16 cells).
- Reference row per feature set: C = 1, gamma = "scale" (scikit-learn default), not eligible for selection.
- Both feature sets (price only, price + OVX + events), no class weights (calibration), same walk-forward folds, headline r = 3.
- Total settings: 2 x (5 + 16) + 2 reference = 44.
- Polynomial kernel (lecture workflow 3) is not run: the lecture itself advises against reporting it (same score, most parameters to justify) and the project plan names RBF. Can be added if wanted.

**Simplest first (for the one-SE rule):** linear: smaller C first. RBF: smaller gamma first (smoother boundary), then smaller C.

**Selection, fixed now (because the plain one-SE rule picked a degenerate forest in step 20c):** for each kernel and feature set two arms are evaluated and clearly labelled:
- (a) the **one-SE choice** (the declared rule);
- (b) the **best-mean setting**, chosen on the folds it is scored on and therefore optimistic.
A model is adopted only if arm (a) passes the adoption rule of step 20. If only (b) passes, it is reported as "not adopted, selected on the scored folds, would need confirmation on untouched data". For both arms the number of distinct predicted probabilities per year is reported, to spot a constant (degenerate) forecast.

**Adoption rule against the locked logistic (r = 3), unchanged:** (1) mean and pooled PR-AUC both higher; (2) cheaper at r = 3 with a 60-day block-bootstrap interval of the saving that excludes zero; (3) better in more than half the scored years.
**Paired-SE diagnostic** (added afterwards in 20c) is shown next to the heatmaps; it does not change decisions.
**Expectation:** like the forest, an RBF SVM cannot extrapolate beyond the training range (its kernel decays to a constant far from the training points), so 2020 will probably be weak; the linear SVM can extrapolate.

### Step 20d results (as declared, unweighted) and amendment (written before the amended run)

**Result as declared (no class weights, Platt scaling, lecture grids; 44 settings):** poor everywhere. Examples at r = 3 (locked logistic 31.4): linear price only 62-64, linear extended 42.5-44.2, RBF price only 61-63, RBF extended 47.3. Pooled PR-AUC 0.20-0.56 against 0.632 (linear price only 0.204: below the no-skill level of 0.21). All arms fail the adoption rule; savings are negative and most intervals exclude zero in the wrong direction (e.g. -12.8 with interval -28.2 to -0.4 for linear extended). Brier 0.149-0.166 (reference for always predicting 21%: 0.166); the highest probability any arm outputs is 0.31-0.66.

**Diagnosis (scratch checks, not a coding bug):**
- The unweighted linear SVM (C = 1) puts the 5th to 95th percentile of its training decision values at exactly -1.00 (1,055 of 2,571 days are support vectors): hinge loss is flat past the margin (Lecture 11), so almost all "not high-volatility" days tie at -1 and the ranking among them is lost.
- With almost no spread to calibrate, the Platt fit is unstable: the fitted slope is +484 in 2014, -1,122 in 2016, -981 in 2017, and small values in other years, so the ranking is inverted in some folds. Calibrating on shuffled internal folds does not fix it (pooled 0.417).
- Raw decision-function ranking, 2014-2023, pooled / mean over scored years: logistic 0.632 / 0.438; linear C = 0.01, 1, 100: 0.333 / 0.385, 0.366 / 0.383, 0.379 / 0.396; RBF C = 1 gamma = 0.01: 0.561 / 0.397; **linear C = 1 with `class_weight="balanced"`: 0.622 / 0.432**.

**Amendment (made after seeing the unweighted results; this is a post-hoc change and is reported as one):** for the SVM only, repeat the same grids (same lecture grids, same two feature sets, same folds, same selection rules, same adoption rule) with `class_weight="balanced"`, still followed by Platt scaling. Rationale: for the SVM the weights are what keeps a ranking signal at all, and the Platt step is what restores honest probabilities (it fits a monotone map from decision values to probabilities, which also absorbs the shift that the weights cause). The earlier reasoning against class weights applied to the logistic regression, where no recalibration step follows. Both rounds are reported. Settings tried for the SVM: 44 + 44 = 88. The unweighted round stays in the notebook as the declared result.

### Step 20d results: Model 3, SVM (`notebooks/03_models.ipynb`)

Followed Lecture 11: scale first (log of the volatility columns + `StandardScaler`, inside each fold), Platt scaling through `CalibratedClassifierCV(SVC(), ensemble=False)` instead of `probability=True`, C x gamma tuned together on the lecture grid with the whole heatmap shown, linear first then RBF. `src/models.py` gained `svm_model` and the shared `log_and_scale` helper (logistic model reproduces the locked results exactly after the refactor).

**Declared round (no class weights):** fails. Mean PR-AUC 0.32-0.47, pooled 0.20-0.56, cost at r = 3 of 42-64 against 31.4 (locked). All 7 candidate arms fail the adoption rule, most with savings whose interval lies below zero.

**Diagnosis:** the linear SVM's training decision values are -1.00 from the 5th to the 95th percentile (hinge loss flat past the margin, 1,055 of 2,571 days are support vectors), so most days tie and the ranking is lost (raw-score pooled PR-AUC 0.366 against 0.632 for the logistic). The Platt slope is unstable: +484 (2014), -1,122 (2016), -981 (2017). With `class_weight="balanced"`: raw pooled 0.622, mean 0.432, Platt slopes -0.62 to -0.97 in every year.

**Amended round (balanced class weights + Platt; post-hoc change made after seeing the declared round, logged before running):** same grids and rules. 8 candidate arms, none adopted.

| Arm (r = 3) | PR-AUC mean | pooled | Brier | Cost | Saving vs locked (interval) | Years better |
|---|---|---|---|---|---|---|
| Locked logistic | 0.438 | 0.632 | 0.116 | 31.4 | | |
| Linear, price only (one-SE, C=0.01) | 0.431 | 0.630 | 0.117 | 31.3 | 0.12 (-1.2 to 1.4) | 2/7 |
| Linear, price only (best, C=0.1) | 0.432 | 0.632 | 0.117 | 30.8 | 0.58 (-0.7 to 1.7) | 3/7 |
| Linear, extended (one-SE, C=0.01) | 0.487 | 0.658 | 0.114 | 30.0 | 1.43 (-3.5 to 7.2) | 6/7 |
| Linear, extended (best, C=0.1) | 0.487 | 0.660 | 0.115 | 29.0 | 2.36 (-2.1 to 7.8) | 6/7 |
| RBF, price only (one-SE, gamma 0.001, C 0.1) | 0.418 | 0.559 | 0.132 | 35.4 | -4.02 (-8.5 to 0.5) | 3/7 |
| RBF, price only (best, gamma 0.001, C 100) | 0.436 | 0.632 | 0.117 | 30.7 | 0.66 (-0.7 to 2.0) | 4/7 |
| RBF, extended (one-SE, gamma 0.001, C 0.1) | 0.430 | 0.605 | 0.127 | 40.9 | -9.46 (-17.8 to -2.4) | 3/7 |
| RBF, extended (best, gamma 0.001, C 100) | 0.485 | 0.636 | 0.120 | 29.8 | 1.58 (-3.5 to 7.5) | 5/7 |

**Findings**
- The balanced SVM matches the logistic regression and nothing more. No arm passes criterion 2.
- The RBF kernel is only competitive at gamma = 0.001 (nearly linear); with gamma = 1 the price-only mean PR-AUC is 0.348-0.375 and the cost up to 46 (bias-variance, Lecture 6). The scikit-learn default (gamma = scale) scores 0.372 and 0.389.
- The one-SE rule again picks the smoothest corner (gamma 0.001, C 0.1), which underfits; best-mean arms are shown next to it.
- With OVX and events, the logistic, the linear SVM and the small-gamma RBF all reach mean PR-AUC of about 0.48-0.50 and cost 29-30 at r = 3, and are all dearer than the locked model at r = 4 and r = 5: the gain depends on the features and r, not on the model, and is not significant. In 2016 all extended arms fall to about 0.05.
- SVM settings tried in total: 88.

**Be able to explain:** the maximum margin and support vectors; why C is the price of a violation (bias-variance); what gamma controls and why large gamma overfits; why scaling matters for a distance-based kernel; why `probability=True` is replaced by `CalibratedClassifierCV`; why hinge loss gives tied scores on imbalanced data and how class weights fix the ranking while Platt scaling restores probabilities; why the amendment is reported as post-hoc.

**Status:** done; awaiting review. Next: Model 4 (gradient boosting, Lecture 12 recipe).

### Step 20e plan: Model 4, gradient boosting (`notebooks/03_models.ipynb`; written before running)

Follows Lecture 12 (recipe: starting settings with early stopping first, no grid; then a small `learning_rate` x `max_depth` grid; extra regularisation next; choose by CV). `HistGradientBoostingClassifier`, same two feature sets, same folds, same metric, same selection and adoption rules as Models 1-3. No scaling or log transform (trees only compare values), no class weights (probabilities stay on the base rate).

**One adaptation, declared now.** The lecture uses `early_stopping=True`. HistGB then holds out a *random* 10% of the training rows to decide when to stop. Neighbouring days share 9 of 10 target days (same leak that ruled out the forest's OOB score), so the stopping loss would look too good and stop too late. The grid therefore uses chronological early stopping: the last 20% of the training rows (after a 10-day purge) decide the number of trees (lowest log-loss, budget 2000 trees), then the model is refitted on all training rows with that number. The lecture's built-in early stopping is run on the starting settings only, as a side comparison.

**Rounds**
1. Starting settings (`learning_rate=0.05`, `max_depth=4`, budget 2000, early stopping), both stopping variants, both feature sets. No grid. Report the number of trees chosen per fold and whether the 2000 budget is ever reached.
2. Small grid, chronological stopping: `learning_rate` in {0.01, 0.05, 0.1} x `max_depth` in {2, 3, 4, 6} per feature set (24 settings). Depth 2 is added to the lecture's 3-6 because the signal is weak and the data small. The tree count is not tuned.
3. Regularisation (lecture step 4), on the best-mean (`learning_rate`, `max_depth`) of round 2 per feature set: `min_samples_leaf` in {20, 50, 100, 200} x `max_features` in {1.0, 0.5} (8 settings per set).
4. Declared selection: one-SE rule (simplest first = shallower, then smaller learning rate) per round, with best-mean arms and the paired-SE diagnostic shown beside it as for the forest. Adoption rule against the locked model unchanged (step 20). Settings tried are counted and reported.
5. Permutation importance (Lecture 12, pitfall 3) for the best boosting arm, on the validation years (PR-AUC as the score), since `HistGradientBoostingClassifier` has no `feature_importances_`.
6. After Model 4: one closing section that puts the best arm of every model family side by side (cost table, per-year PR-AUC) and states the Part 1 decision.

**Expectation (stated before running):** boosting should not beat the locked logistic; like the forest it cannot extrapolate (2020), and with ~2,500-3,300 overlapping, noisy rows it will mostly fit noise unless leaves are large.

### Step 21 plan, details (added before running; the notebook is `notebooks/04_pairs.ipynb`)

- **Model tested:** the final model of step 20, which stays the locked logistic regression (price only, C = 1, features from the pair's own close) unless step 20 adopts another model. Only that model is run; nothing is tuned per pair. If step 20 ends with a different model, this plan is updated here before anything runs.
- **Data:** Yahoo Finance daily OHLC from 2010 for EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF, USDSEK, and USDNOK as reference row (`src.data.load_pair`, cached under `data/raw/pairs/`, same bad-tick cleaning as USD/NOK; dropped rows are listed in the notebook). Each pair uses its own trading calendar. USD/NOK is rerun through this new path as a check: it must reproduce the step 20 locked results.
- **Design A (headline, refit per pair):** same purged expanding walk-forward folds (validation years 2012-2023, 10-day purge), the label cutoff is the 80th percentile of that pair's forward volatility in the fold's training rows, the model is refitted in every fold, and the persistence baseline (rank by 20-day volatility, cutoff tuned on earlier years) is rebuilt per pair. A year is scored if it has at least 10 high-volatility days and is 2014 or later, so the number of scored years can differ by pair and is reported. The test set (2024 onward) stays unopened for every pair.
- **What is reported per pair:** mean and pooled PR-AUC against the no-skill rate, Brier score, cost per 100 days at r = 3 (headline) and r = 4 for the model (alert at p >= 1/(1+r)) and for persistence (tuned cutoff), the saving over persistence at r = 3 with a 60-day block-bootstrap interval, the number of scored years in which the model beats persistence, and PR-AUC per scored year. Because the pair's own base rate differs year to year, PR-AUC is always read against the no-skill rate of the same year.
- **Design B (secondary, frozen transfer):** the model fitted on USD/NOK only (same folds, USD/NOK label cutoff), applied unchanged to each pair's features. Only the ranking is compared (PR-AUC against the pair's own labels), because USD/NOK-trained probabilities are not calibrated to another pair's volatility level. Reported next to design A, not as a headline.
- **Not done on purpose:** no OVX (oil implied volatility is a NOK/CAD story), no events, no per-pair tuning; one model, seven pairs. Conclusions only about this model.
- **Expectation (stated before running):** the model should beat no-skill on every pair, since volatility clusters in all currencies. Persistence will be hard to beat, as it is for USD/NOK (saving not significant). Calibration may differ by pair.

## Step 22: stress test, 2014-2015 oil shock (plan written before running; `notebooks/06_stress_test.ipynb`)

**Question (from the project description):** trained strictly on data before June 2014 and then frozen, does the model warn through the late-2014 oil collapse, how do the linear model and the tree models compare under this structural break, and what happens to calibration?

**Design.**
- **Training:** rows with t + 10 trading days before 2014-06-01 (the label at t looks 10 days ahead), from the start of the data. The high-volatility label cutoff is the 80th percentile of forward volatility in these training rows and stays **frozen** for the whole stress window. No retraining and no refitting at any point.
- **Models (price features only, final settings of step 20):** locked logistic (C = 1); random forest (300 trees, min_samples_leaf 50, max_features 4); gradient boosting (learning rate 0.1, depth 3, chronological early stopping on the last 20% of the training rows); persistence (alert when 20-day volatility is above the cutoff that minimises the r = 3 cost on the training rows). The SVM is left out (it matched the logistic regression).
- **Stress window:** 2014-06-02 to 2015-12-31, scored day by day. Labels use the frozen cutoff, so the share of high-volatility days in the window is far above 20%, which is the point of the test; the no-skill PR-AUC is that share.
- **Reported:** (1) timeline of USD/NOK, Brent, forward volatility against the frozen cutoff, and each model's probability; (2) early warning: the date each model's first alert (p >= 0.25, persistence rule for persistence) and the date the first high-volatility day occurs, the number of days between them, and the share of high-volatility days in the window that were alerted (recall) and the precision; (3) PR-AUC against no-skill and cost per 100 days at r = 3 and r = 4; (4) calibration: mean predicted probability and actual rate in the window, Brier score, highest predicted probability per model, calibration table by probability bin; (5) the training maximum of 20-day volatility against the window maximum (the extrapolation check).
- **Expectation (stated before running):** the features are backward-looking, so no model warns before volatility has started rising; the first alerts come after the first high-volatility days. The logistic regression can go beyond the training range and will predict higher probabilities in late 2014, the tree models cannot (their probabilities are capped by training-day averages). All models will under-predict (mean probability well below the actual rate of high-volatility days), since the frozen label cutoff is far below the new volatility level.
- No tuning in this step and no change to any model after seeing the results. The test set (2024 onward) is not used.

## Step 23: equity indices (plan written before running; section 4 of `notebooks/04_pairs.ipynb`)

**Question:** does the same model work on equity indices, a different asset class? **Design:** exactly design A and design B of step 21 on the S&P 500 (`^GSPC`) and the Nasdaq Composite (`^IXIC`), Yahoo Finance daily OHLC from 2010, same folds, label cutoff per index, locked logistic (price features from the index close), persistence per index, r = 3 and r = 4, no per-index tuning. Bad-tick cleaning for indices is limited to a close outside the day's high-low range (the spike rule used for FX would delete real equity crash and rebound days, e.g. March 2020), and the number of such rows is printed. Annualisation uses 252 days as for FX. The test set (2024 onward) stays unopened for the indices. **Expectation:** the model beats no-skill on both (volatility clustering is strong in equities); it roughly matches persistence; calibration may be off because equity volatility spikes are larger and more asymmetric, and the volatility of equities is higher after down moves (leverage effect), which `ret_5d` can partly capture.

## Step 24: the single test-set read (plan written before running; nothing has been run on 2024 onward)

- **Model:** the locked logistic regression (log of 5-day and 20-day realized volatility, vol ratio, 5-day return; standardised; L2, C = 1, no class weights), fitted once on all rows with t + 10 trading days before 2024-01-01 (from the start of the data). The label cutoff is the 80th percentile of forward volatility in these rows (fixed from now on).
- **Test data:** all rows of `data/processed/merged.parquet` from 2024-01-01 that have a defined label (merged file last date 2026-09-21, sha256 `8ab0bd78f404a67e7eba17c367c2fbfaf3310fc3c529d87507ec9bcdedcc2075`; any later pull is not used). USD/NOK only. No tuning, no refit, no model change after reading.
- **Metrics, read exactly once, at the headline r = 3:** (a) PR-AUC over the whole test period (pooled) against the no-skill rate (share of high-volatility days) and against persistence; (b) cost per 100 days at r = 3 with the cutoff p >= 0.25 for the model, with the persistence cutoff fixed at the value tuned on the 2014-2023 validation predictions at r = 3, and the two trivial rules (never alert: cost = 3 x positive rate; always alert: cost = share of non-high days); (c) Brier score and the count of alerts, hits and misses; (d) 60-day block bootstrap (10,000 resamples, seed 42) interval for the PR-AUC and for the cost saving against persistence.
- **Reporting rule:** the numbers are reported as they come, in the report, whatever they are, with the caveat that the test period has very few high-volatility days (about 33 of 696 in an earlier count), so intervals are wide. The test set is not used for any decision.
- **Expectation (stated before running):** the base rate in the test period is far below 20% (the period is calm compared with the training history that defines the cutoff), so the model will over-predict (mean probability above the actual rate) and the cost at r = 3 will be mostly false alarms; PR-AUC will be above the no-skill rate but low in absolute terms and with a very wide interval.
- **When:** last, after Part 1, Part 2, the stress test and the indices are final and the assets are built.

## Step 25: report assets (plan written before building)

After the `03` run is verified: one script (`scripts/make_report_assets.py`) regenerates every figure (PNG, 200 dpi, `figures/`), every table (CSV, `tables/`) and `tables/results_summary.json` (per-year and pooled PR-AUC, Brier, cost at r = 3 with the bootstrap interval, adoption-rule results, settings tried, pair and index results, stress-test results; the test-set block is written only by the step 24 script). `requirements.txt` pinned to the installed versions, seeds and data pull dates and sources listed in `tables/data_sources.csv`, and a list of deviations from what was pre-declared (`tables/deviations.csv`).

### Step 22 results (`notebooks/06_stress_test.ipynb`)

Training rows 2010-01-01 to 2014-05-16 (1,118), frozen cutoff 0.1447; window 2014-06-02 to 2015-12-31, 414 days, 33% high-volatility days (no-skill PR-AUC 0.326). 20-day volatility stays inside the training range (window max 0.192, training max 0.234).

| | PR-AUC | cost r=3 | cost r=4 | recall | precision | first alert (first high-vol day 2014-11-18) |
|---|---|---|---|---|---|---|
| logistic | 0.488 | 53.6 | 55.8 | 0.67 | 0.51 | 2014-12-08 |
| forest | 0.544 | 48.8 | 56.3 | 0.73 | 0.51 | 2014-12-03 |
| boosting | 0.503 | 64.3 | 75.1 | 0.50 | 0.52 | 2014-10-17 (a false alarm) |
| persistence | 0.485 | 49.3 | 58.5 | 0.72 | 0.52 | 2014-12-03 |
| never alert / always alert | 0.326 | 97.8 / 67.4 | 130.4 / 67.4 | | | |

**Findings:** no early warning (all alerts 11-14 trading days after the first high-volatility day); every model under-predicts (mean p 0.21-0.24 vs 0.33); boosting is over-confident (41 days above 0.7, 51% right, highest p 0.98) and dearer than always alerting at r = 4; the extrapolation expectation was not testable because the window stays inside the training range. Differences among logistic, forest and persistence are small relative to the noise of one episode.

**Be able to explain:** why a frozen model is late (backward-looking features); why the trees do not fail here (2014-15 level is inside the 2010-11 range) but did in 2020; why a frozen label cutoff makes the base rate 33%; why boosting's top probabilities are over-confident.
**Status:** done.

### Step 21 and 23 results (`notebooks/04_pairs.ipynb`)

USD/NOK through the new data path reproduces the locked model (mean PR-AUC 0.43766, cost 31.402). Locked logistic refitted per asset (design A), scored years 2014-2023 with at least 10 high-volatility days (4 to 9 per asset):

| | scored yrs | no-skill | persistence PR-AUC | model PR-AUC | cost r=3 model / persistence | saving (interval) | years better |
|---|---|---|---|---|---|---|---|
| USDNOK | 7 | 0.300 | 0.431 | 0.438 | 31.4 / 38.5 | 7.1 (-0.3 to 17.6) | 4/7 |
| EURUSD | 5 | 0.192 | 0.213 | 0.225 | 27.5 / 30.5 | 3.0 (-5.4 to 13.6) | 4/5 |
| GBPUSD | 9 | 0.261 | 0.345 | 0.350 | 53.8 / 60.3 | 6.5 (-3.1 to 18.6) | 7/9 |
| USDJPY | 7 | 0.235 | 0.346 | 0.363 | 34.2 / 36.8 | 2.7 (-3.0 to 6.5) | 3/7 |
| AUDUSD | 5 | 0.272 | 0.413 | 0.410 | 29.8 / 31.1 | 1.3 (-2.5 to 6.2) | 2/5 |
| USDCAD | 6 | 0.197 | 0.345 | 0.333 | 27.1 / 26.5 | -0.6 (-4.8 to 4.1) | 1/6 |
| USDCHF | 4 | 0.215 | 0.251 | 0.267 | 24.6 / 26.7 | 2.1 (-2.8 to 8.0) | 2/4 |
| USDSEK | 6 | 0.170 | 0.212 | 0.208 | 25.6 / 32.4 | 6.8 (-2.9 to 20.2) | 1/6 |
| SP500 | 8 | 0.290 | 0.454 | 0.505 | 30.7 / 37.5 | 6.9 (0.7 to 14.2) | 7/8 |
| NASDAQ | 9 | 0.315 | 0.500 | 0.534 | 32.7 / 38.9 | 6.2 (1.0 to 11.6) | 8/9 |

**Findings.** Beats no-skill everywhere (edge small for EURUSD, USDCHF, USDSEK; below no-skill in 2015 for EURUSD and USDCHF, the SNB franc shock). Currencies: within +-0.02 PR-AUC of persistence, cheaper at r = 3 on 7 of 8 but no interval excludes zero. Equity indices: clearly better than persistence and the only assets with an interval that excludes zero (also at r = 4: 35.8 and 39.9 against 48.2 and 48.6). Reason: coefficient on `ret_5d` is -0.49 and -0.48 for the indices (leverage effect) and between -0.14 and +0.14 for currencies. Calibration travels partly (too high on EURUSD, USDCHF, USDCAD, USDSEK; close on NOK, GBP, JPY and the indices). Frozen transfer (design B) is within +-0.017 of refitting for currencies but clearly worse for indices (0.411 and 0.459 against 0.505 and 0.534). The index expectation of step 23 (roughly matches persistence, calibration may be off) was wrong in the favourable direction; the index result was not tuned for. Cautions: 4-9 scored years per asset; pairs share the USD and crises; the two indices are heavily overlapping. Test set not used for any asset. Settings tried: none (one fixed model).

**Deviation:** step 21's early plan text said "label cutoff from 2010-2018 training data, folds 2014-2023"; the notebook uses the Part 1 folds (validation years 2012-2023, scored from 2014) so that USD/NOK reproduces Part 1 exactly.

**Status:** done.

## Step 26: implied-volatility benchmark for the equity indices (plan written before running; `notebooks/07_vix_benchmark.ipynb`)

**Why:** step 23 showed the locked model beating *persistence* on the S&P 500 and Nasdaq. Persistence is a weak benchmark for equities; the practitioner benchmark is market-implied volatility (VIX for the S&P 500, VXN for the Nasdaq-100). This step asks how much the price-only model adds beyond, or loses against, the implied-volatility measure. Added after seeing the step 23 result and logged here before anything is run.

**Data (public, FRED):** `VIXCLS` (CBOE VIX) for the S&P 500, `VXNCLS` (CBOE Nasdaq-100 volatility index) for the Nasdaq Composite. Aligned to each index's trading days, forward-filled across holidays only (never backward). The index is computed from option prices at the equity close, so its value on day *t* is known at the close of day *t*.

**Design:** same label cutoffs, folds (validation 2012-2023, scored 2014-2023 with at least 10 high-volatility days), cost (r = 3 headline, r = 4 shown) and bootstrap (60-day blocks, 10,000 resamples, seed 42) as step 23. No tuning anywhere (logistic C = 1, fixed in advance). Arms per index:
1. **persistence:** rank by 20-day realized volatility (as in step 23);
2. **implied-vol rule:** rank by the implied-volatility index, alert cutoff tuned on earlier years (the same treatment as persistence);
3. **price only:** the locked model;
4. **implied only:** logistic regression on log(index level) alone (calibrated probabilities from the implied-volatility index);
5. **price + implied:** the locked features plus log(index level).
Comparisons with a bootstrap interval of the r = 3 saving, per-year PR-AUC and years better: (3) vs (2); (5) vs (3); (5) vs (4); (4) vs (2).

**Expectation (stated before running):** implied volatility is forward-looking (it prices the next 30 days), so the implied-vol rule will beat persistence and probably the price-only model; price + implied will be the best or tied best; the price-only model's advantage over persistence will not mean it beats implied volatility. The honest claim for the price-only model on equities is then "better than persistence, behind a market-implied benchmark".

**Notes:** adds `vix_level` to `LOG_COLUMNS` in `src/models.py` (log scale, like `ovx_level`; no effect on earlier results), and `load_implied_vol` to `src/data.py`. The test set (2024 onward) stays unopened.

### Step 26 results (`notebooks/07_vix_benchmark.ipynb`)

S&P 500 against VIX (8 scored years), Nasdaq Composite against VXN (9 scored years); logistic C = 1 in every arm, nothing tuned.

| r = 3 | PR-AUC mean (S&P / Nasdaq) | cost per 100 days (S&P / Nasdaq) |
|---|---|---|
| persistence (20-day vol) | 0.454 / 0.500 | 37.6 / 38.9 |
| implied-vol rule (tuned cutoff) | 0.568 / 0.582 | 35.1 / 34.7 |
| price only (locked) | 0.505 / 0.534 | 30.7 / 32.7 |
| implied only (logistic on log level) | 0.568 / 0.582 | 29.3 / 27.9 |
| price + implied | 0.556 / 0.575 | 29.2 / 27.7 |

**Findings:** (1) implied volatility ranks better than the price-only model (better in 7/8 and 9/9 years; pooled PR-AUC equal on the S&P 500); (2) in cost the price-only model is within the noise of the calibrated implied-only model (savings 1.4, interval -3.7 to 6.3, and 4.9, -0.2 to 10.7); (3) the calibrated logistic on the implied index beats the tuned-cutoff implied rule (5.8, 1.1 to 11.8; 6.8, 1.9 to 12.7) with identical ranking, so calibration plus the cost-theory cutoff is what pays; (4) the implied rule does not clearly beat persistence in cost (2.4, -3.3 to 8.7; 4.3, -2.2 to 11.0); (5) price + implied is no better than implied only (0.1 and 0.2), but beats price only on the Nasdaq (5.1, 0.5 to 10.7; 9/9 years). The expectation of step 26 held on ranking (implied better than price-only), and was too strong on price + implied being best (tied with implied only). Honest claim for the report: better than persistence, level with a calibrated implied-vol model in cost, behind it in ranking. Test set not used.

**Be able to explain:** what VIX is and why it is forward-looking; why a tuned cutoff on a rank score can cost more than a calibrated probability with the cost-theory cutoff; why PR-AUC is the same for the rule and for the logistic on the same series; why a statistically indistinguishable cost does not mean equal quality.

**Status:** done.

### Step 20e results: Model 4, gradient boosting (`notebooks/03_models.ipynb`)

`src/models.py` gained `ChronologicalBoosting` and `boosting_model`. Followed the Lecture 12 recipe: starting settings with early stopping (no grid), learning rate x depth grid (3 x 4), regularisation (`min_samples_leaf` x `max_features`, 4 x 2), permutation importance. Tree count never tuned (budget 2000). 44 runs in total.

- Starting settings (lr 0.05, depth 4): mean PR-AUC 0.426 / 0.409 (price only / extended) with chronological stopping, 0.416 / 0.382 with the lecture's built-in stopping. Chronological tree counts are erratic (3 to 1,893 across folds; hold-out of about 500 overlapping rows), built-in 37 to 365.
- Grid: mean PR-AUC 0.403-0.430 (price only), 0.390-0.425 (extended); learning rate matters little, depth 6 is worse. Best mean: (0.1, 3) price only, (0.05, 2) extended.
- Regularisation: no effect for price only (0.407-0.430); for extended, leaf 200 lifts mean PR-AUC 0.425 to 0.469, pooled 0.442 to 0.569, Brier 0.142 to 0.117, cost at r = 3 from 36.2 to 27.9.
- Best boosting arm (extended, lr 0.05, depth 2, leaf 200): cost 27.9 against 31.4 (saving 3.5, interval -0.5 to 8.0), cheaper at r = 1 to 5, dearer at r = 10; fails criterion 1 (pooled 0.569 < 0.632) and criterion 2; 4/7 years better. 2020: 0.638 (price only 0.605) against 0.756. Not adopted.
- Permutation importance: vol_20d dominates (0.067 price only, 0.075 extended); extended also ovx_level 0.029, CPI flag 0.016, payrolls 0.010, FOMC 0.006.

**Part 1 decision:** none of the eight best-mean arms is adopted; the locked logistic regression (price only, C = 1, alert at p >= 0.25) is the final model. Settings tried: logistic 14, forest 54, SVM 88, boosting 44.

**Be able to explain:** residuals as negative gradients (log-loss gives y - p); why shallow trees and a small learning rate; why a random early-stopping hold-out leaks here; why the tree count is not grid-searched; why leaf 200 helps the extended set; why permutation importance replaces `feature_importances_`; why correlated features understate importance.

**Status:** done. Part 1 closed.

### Step 24 pre-run checks (done immediately before the test-set read)

Unit tests (`tests/test_leakage.py`, 5 passed): training labels never reach the validation year; forward volatility uses only the next 10 days; price features do not look ahead; the label cutoff and predictions of a fold do not change when data after the training window is altered; chronological early stopping runs. `requirements.txt` pinned (scipy and nbformat added). Data file sha256 checked by the script against the value logged in step 24. The user asked for the code to be finished and the read to be done after all other steps were final (2026-11-12); the script refuses to run twice.

### Step 24 results: the single test-set read (2026-11-12, `scripts/read_test_set.py`, output `tables/test_set_result.json`, `figures/fig_test_set.png`)

Locked logistic regression fitted once on rows before 2024 (label cutoff 0.1432 annualised); 696 test days (2024-01-01 to 2026-09-07), **28 high-volatility days (4.0%)**, against 20% by construction in the training rows.

| | value |
|---|---|
| PR-AUC, model (bootstrap interval) | **0.078** (0.004 to 0.216) |
| PR-AUC, persistence / no-skill | 0.084 / 0.040 |
| Cost per 100 days at r = 3, model | 14.8 (47 alerts, 7 hits, 21 missed) |
| persistence (cutoff 0.1215 tuned on 2014-2023) | 15.5 |
| never alert / always alert | 12.1 / 96.0 |
| Saving over persistence (interval) | 0.7 (0.14 to 1.58) |
| Brier / mean predicted probability | 0.052 / 0.102 (actual rate 0.040) |

**Reading.** As expected before the run: the test period is calm compared with the history that defines the label, so the model over-predicts (mean probability 0.10 against an actual 0.04) and most alerts are false alarms. The ranking is about 2 times the no-skill level but low in absolute terms and with a very wide interval (28 positives); it is level with persistence (0.078 against 0.084). At r = 3 the model costs more than never alerting (14.8 against 12.1): with a base rate of 4% an alert at p >= 0.25 does not pay for itself, which is the cost rule working as designed on a base rate far below the 20% that the cutoff p >= 1/(1+r) implicitly assumes for this calibration. The saving over persistence is 0.7 per 100 days with an interval just above zero, a statistically detectable but economically trivial difference (both rules are dearer than never alerting). Nothing was changed after the read. Declared expectation: confirmed on every point.

**Be able to explain:** why the test base rate (4%) differs from 20% (label cutoff from training history, calm 2024-2026); why mean predicted probability is too high; why "never alert" is cheaper here; why PR-AUC must be read against the no-skill level; why the interval is wide (28 positives, blocks of 60 days); why this is not a reason to change the model after the fact.

**Status:** done; the test set is not to be read again (the script refuses to).

## Step 27: report-writing outputs (2026-11-15; nothing here changes a model, setting or result)

New or extended outputs requested while writing the report. `scripts/make_report_assets.py` now also writes `tables/T4_models_r3.csv` (no-skill, never/always alert, persistence, one-feature ablation, HAR and GARCH benchmarks, locked model and the eight final arms, all at r = 3), `tables/onset_pr_auc.csv`, `tables/T7_implied_vol_arms.csv` and `T7_implied_vol_head_to_head.csv`, the column "why not scored" in `tables/folds.csv`, and `figures/F1_usdnok_volatility.png`. `scripts/make_data_tables.py` writes `tables/data_sources.csv`, `descriptive_merged.csv`, `descriptive_returns_forward_vol.csv`, `asset_coverage.csv` and `test_set_data_facts.csv`.

- **HAR and GARCH** are not in the `src/` pipeline; they are re-implemented in the assets script exactly as pre-declared in step 14 and reproduce the step 14 numbers (asserted: HAR 0.426 / 0.624 / Brier 0.118 / cost 34.8 at r = 4; GARCH 0.410 / 0.610 / 0.121 / 35.3). At r = 3 the costs are 31.1 (HAR) and 35.1 (GARCH).
- **One-feature ablation** (logistic on log 20-day volatility only): mean PR-AUC 0.4306 (equal to persistence, since a monotone transform of the same score ranks days identically within a fold), pooled 0.626, Brier 0.1165, cost 30.6 at r = 3, against 31.4 for the locked four-feature model: the four-feature model is not better than one feature on cost; most of the saving over persistence comes from calibration with the cost-theory cutoff.
- **Onset PR-AUC** (pooled 2014-2023 over 2,093 onset days, 245 positives): persistence 0.378, locked 0.370, reproduced from the earlier steps.
- **Data pulls:** Part 1 (notebooks 01-03) uses `data/processed/merged.parquet` (4,345 rows, 2010-01-01 to 2026-09-21, Yahoo pulled 2026-09-21); `04_pairs` and `07_vix_benchmark` use fresh pulls from 2026-11-11 (USD/NOK 4,381 rows to 2026-11-10). On the 3,639 days before 2024 the two USD/NOK pulls are identical (0 differing closes), so no validation result depends on the pull; the closes after 2024-01-01 differ by up to 0.032 between the pulls (the test-set read used the pinned September file).
- **Test set:** already read once on 2026-11-12 (step 24).

## Step 28: checks requested during the report review (2026-11-16; scratch script, nothing changed in any model or result)

- **Timing of FRED series against Yahoo FX dates.** Fed noon-rate return on day d correlates 0.006 / 0.194 / 0.773 with the Yahoo USD/NOK return on rows d-1 / d / d+1, so Yahoo's FX date labels run about one day late. OVX (FRED, correct trading date) therefore overlaps with the first day of the 10-day target (OVX log change at row t correlates 0.068 with |return| at row t+1, 0.007 at row t). Re-running the extended logistic with OVX lagged one row: C = 1 mean PR-AUC 0.495 -> 0.502, pooled 0.645 -> 0.643, cost r = 3 30.7 -> 31.2; C = 10 0.497 -> 0.502, 0.645 -> 0.643, 31.0 -> 31.4; price + OVX level 0.444 -> 0.445. The overlap does not explain the OVX gain. The reference model uses Yahoo prices only and is unaffected; event dates are scheduled in advance.
- **Savings of the theory-cutoff models over tuned persistence, by r (60-day block bootstrap):** reference model r = 1: 3.0 (0.2 to 7.5), r = 2: 3.1 (-1.2 to 10.0), r = 3: 7.1 (-0.3 to 17.6), r = 4: 1.7 (-1.9 to 6.4), r = 5: 4.5 (-0.9 to 11.7), r = 10: 12.7 (-1.4 to 31.2); one-feature logistic r = 1: 2.5 (-0.2 to 7.0), r = 2: 3.1 (-1.0 to 9.7), r = 3: 8.0 (0.5 to 18.3), r = 4: 2.2 (-1.9 to 7.6), r = 5: 5.1 (-1.2 to 13.4), r = 10: 13.2 (-0.9 to 31.8). Cheaper at every r; the interval excludes zero only at r = 1 (reference) and r = 3 (one-feature). The one-feature model is a post-hoc diagnostic (step 27).
- Logistic with a cutoff tuned on earlier years, r = 3: 36.3. Pooled days 2014-2023: 2,589; days in the seven scored years: 1,811.
- **Adoption rule at r = 4** (the originally planned ratio), same eight arms: none adopted. Closest: price-only SVM passes criteria 2 and 3 (saving 2.05, interval 0.08 to 4.56; 4/7 years) but fails criterion 1 (mean PR-AUC 0.436 < 0.438).
- **SVM with purged internal Platt folds** (five contiguous blocks, ten-day gap each side): ranking unchanged (mean PR-AUC 0.436 and 0.487), pooled 0.626 and 0.654, cost r = 3 30.4 and 28.0 (reported: 30.7 and 29.0); neither adopted (savings 0.97, -0.58 to 2.55; 3.36, -0.97 to 8.81).
- **Cleaning check against the Fed noon rate (DEXNOUS):** 2019-01-01, 2020-01-01, 2021-01-01 are New Year's Day (no Fed fixing); 2020-03-20 close 7.735 vs Fed 11.684, 2021-12-27 7.999 vs 8.839; 2010-07-01 and 2022-07-11 are closes outside the day's high-low range (rule 1). Rule 2 alone removed 2019-01-01, 2020-01-01 and 2021-12-27, all confirmed as bad quotes.
