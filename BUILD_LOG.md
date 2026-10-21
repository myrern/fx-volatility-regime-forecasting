# Build log: what we built, why, and what to be able to explain

Step-by-step record of the first modelling pipeline in `notebooks/02.ipynb` (logistic regression on the 10-day volatility regime). Each step lists what was built, why, the things to be able to explain, and its status. `CHANGELOG.md` tracks project-level changes and decisions; this file tracks understanding.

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
- A new section at the end of `notebooks/02.ipynb` (marked with its own header cell) that adds four oil features to the four price features: Brent 5-day return, Brent 20-day return, Brent 20-day realized volatility, and the 30-day rolling correlation between Brent and USD/NOK returns.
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
- A second experiment section at the end of `notebooks/02.ipynb` with its own header cell. VIX group: VIX level and its 5-day change. Rates group: US 10Y-2Y yield spread (level) and Fed Funds rate (level).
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
- A third experiment section at the end of `notebooks/02.ipynb` with its own header cell: oil + VIX without any rate feature, and rate changes instead of levels (20-day change in the 10Y-2Y spread, 63-day change in Fed Funds). Truncation test: max difference 0.0.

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
- A fourth experiment section at the end of `notebooks/02.ipynb` with its own header cell. Range-based features use the daily high and low: Parkinson volatility (5-day and 20-day) and the 14-day average true range (ATR) as a share of price. Longer-lag features: 60-day volatility and the ratio 20-day / 60-day. Truncation test: max difference 0.0.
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
- A fifth experiment section at the end of `notebooks/02.ipynb` with its own header cell. `RandomForestClassifier` (300 trees, depth 5, minimum leaf 20) and `HistGradientBoostingClassifier` (depth 3, learning rate 0.05, 200 iterations, minimum leaf 50), both with fixed modest settings, not tuned on the validation years. No scaler. Compared with logistic regression on three feature sets: price only (4), price + oil + VIX (10) and all features (17).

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
- A sixth experiment section at the end of `notebooks/02.ipynb` with its own header cell. Targeted lag features instead of lagging everything: volatility path (5-day change in `vol_20d`, `vol_5d` lagged 5 and 10 days), VIX history (level, 5/10/20-day changes, level relative to its 60-day average) and oil history (Brent 5-day return today and lagged 5 and 10 days, Brent 20-day volatility). Truncation test: max difference 0.0.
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
- A new evaluation section at the end of `notebooks/02.ipynb` with its own header cell. Out-of-fold predictions for persistence and 8 candidate models chosen from earlier experiments before seeing onset results.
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
- A new section at the end of `notebooks/02.ipynb` with its own header cell. HAR daily term `vol_1d` = sqrt(252) x |r_t| (floored at 0.01% per day because 4 days have a zero return), alongside the weekly (`vol_5d`), monthly (`vol_20d`) and an optional quarterly (`vol_60d`) term.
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
- A new section at the end of `notebooks/02.ipynb` with its own header cell. Jumps: largest absolute daily return over 5 and 20 days. Tails: realized kurtosis over 20 days, 20 x sum(r^4) / (sum(r^2))^2. Asymmetry: upside semivolatility over 20 days (days when USD/NOK rose, i.e. NOK weakened) and the upside share of the 20-day variance. Truncation test: max difference 0.0.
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
- A new section at the end of `notebooks/02.ipynb` with its own header cell. 5- and 20-day realized volatility of USD/SEK and EUR/USD, and the 5- and 20-day NOK minus SEK volatility spread. Truncation test: max difference 0.0.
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
- A new section at the end of `notebooks/02.ipynb` with its own header cell. Features: OVX level, 5- and 20-day changes, level relative to its 60-day average. Compared against the earlier Brent group on the same folds. Truncation test: max difference 0.0.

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
- A new section at the end of `notebooks/02.ipynb` with its own header cell. All models use the same four price features, with `vol_5d` and `vol_20d` log-transformed inside the pipeline, then scaled (naive Bayes also run on raw inputs). Same purged yearly folds and label.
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
