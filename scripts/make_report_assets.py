"""Regenerate every figure, table and the results summary used in the report (BUILD_LOG step 25).

Run from the project root:  python scripts/make_report_assets.py
Outputs: figures/*.png (200 dpi), tables/*.csv, tables/results_summary.json.

Only data before 2024-01-01 is used anywhere in this script: the test set is read by a separate, single-use script
(step 24). The final setting of each model family is fixed below (best mean PR-AUC of its own grid in
notebooks/03_models.ipynb); assert_matches_notebook() checks they reproduce the numbers printed there.
"""
import json
import sys
from functools import partial
from pathlib import Path

sys.path.append(".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss

from src import evaluation as ev
from src.data import INDICES, PAIRS, PROCESSED_DIR, load_pair
from src.features import (EVENT_FEATURES, OVX_FEATURES, PRICE_FEATURES, event_features, ovx_features,
                          price_features)
from src.models import boosting_model, logistic_model, random_forest_model, svm_model
from src.stress_test import stress_test
from src.validation import forward_vol, purged_folds, walk_forward_oof

H = 10
R = ev.HEADLINE_R
FIG, TAB = Path("figures"), Path("tables")
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
summary = {}


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=220)
    plt.close(fig)


def save_table(df, name, index=True):
    df.to_csv(TAB / f"{name}.csv", index=index, float_format="%.4f")


# ------------------------------------------------------------------ data, features, folds (USD/NOK)
df = pd.read_parquet(PROCESSED_DIR / "merged.parquet")
if df.index[-1] == pd.Timestamp.today().normalize():
    df = df.iloc[:-1]
events = pd.read_csv(PROCESSED_DIR.parent / "events.csv", parse_dates=["date"])
close = df["usdnok_close"]
fwd = forward_vol(close, H)
test_start = df.index.searchsorted(pd.Timestamp("2024-01-01"))
X_price = price_features(close)
FEATURE_SETS = {
    "price only": X_price[PRICE_FEATURES],
    "price + OVX + events": X_price.join(ovx_features(df["ovx"])).join(event_features(df.index, events, H))[
        PRICE_FEATURES + OVX_FEATURES + EVENT_FEATURES],
}
folds = list(purged_folds(df.index, range(2012, 2024), H, test_start))
persistence = X_price["vol_20d"]
assert df.index[folds[-1][2][-1]] < df.index[test_start]


def oof_for(fs, make):
    return walk_forward_oof(FEATURE_SETS[fs], make, fwd, folds, persistence)


# ------------------------------------------------------------------ the final arm of each family
logit = lambda fs, C: partial(logistic_model, list(FEATURE_SETS[fs].columns), C=C)
C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
locked = oof_for("price only", logit("price only", 1.0))

arms = {"locked (price only, C=1)": locked}
settings_text = {}
for fs, tag in [("price only", "price"), ("price + OVX + events", "extended")]:
    by_c = {C: oof_for(fs, logit(fs, C)) for C in C_GRID}
    best_c = max(C_GRID, key=lambda C: ev.yearly_pr_auc(by_c[C]).mean())
    arms[f"logistic | {tag}"] = by_c[best_c]
    settings_text[f"logistic | {tag}"] = f"C={best_c}"

FOREST = {"price only": dict(min_samples_leaf=50, max_features=4), "price + OVX + events": dict(min_samples_leaf=50, max_features=1)}
SVM = {"price only": dict(kernel="rbf", gamma=0.001, C=100), "price + OVX + events": dict(kernel="linear", C=0.1)}
BOOST = {"price only": dict(learning_rate=0.1, max_depth=3, min_samples_leaf=20, max_features=1.0),
         "price + OVX + events": dict(learning_rate=0.05, max_depth=2, min_samples_leaf=200, max_features=1.0)}
for fs, tag in [("price only", "price"), ("price + OVX + events", "extended")]:
    cols = list(FEATURE_SETS[fs].columns)
    arms[f"forest | {tag}"] = oof_for(fs, lambda fs=fs: random_forest_model(**FOREST[fs]))
    arms[f"SVM | {tag}"] = oof_for(fs, partial(svm_model, cols, class_weight="balanced", **SVM[fs]))
    arms[f"boosting | {tag}"] = oof_for(fs, partial(boosting_model, **BOOST[fs]))
    settings_text[f"forest | {tag}"] = str(FOREST[fs])
    settings_text[f"SVM | {tag}"] = str(SVM[fs]) + ", class_weight=balanced, Platt"
    settings_text[f"boosting | {tag}"] = str(BOOST[fs])


def assert_matches_notebook():
    """Numbers printed in notebooks/03_models.ipynb (mean PR-AUC of the best-mean settings)."""
    expected = {"locked (price only, C=1)": 0.438, "forest | price": 0.431, "forest | extended": 0.441,
                "SVM | price": 0.436, "SVM | extended": 0.487, "boosting | price": 0.430, "boosting | extended": 0.469}
    for name, value in expected.items():
        got = ev.summary(arms[name])["PR-AUC mean"]
        assert abs(got - value) < 0.0015, f"{name}: {got:.4f} vs notebook {value}"


assert_matches_notebook()

# ------------------------------------------------------------------ main tables
fold_rows = []
for yr, tr, va in folds:
    cut = fwd.iloc[tr].quantile(0.80)
    yv = fwd.iloc[va] >= cut
    scored_year = yr >= ev.SCORED_FROM and yv.sum() >= ev.MIN_POSITIVES
    reason = ("" if scored_year else "history only (scoring starts in 2014; short training window)" if yr < ev.SCORED_FROM
              else f"fewer than {ev.MIN_POSITIVES} high-volatility days")
    fold_rows.append({"year": yr, "train rows": len(tr), "label cutoff": cut, "validation days": len(va),
                      "high-vol days": int(yv.sum()), "scored": scored_year, "why not scored": reason})
save_table(pd.DataFrame(fold_rows).set_index("year"), "folds")

main = pd.DataFrame({n: ev.summary(o) for n, o in arms.items()}).T
main["settings"] = pd.Series(settings_text)
main["highest p"] = [ev.scored(o).p.max() for o in arms.values()]
save_table(main, "main_results")

by_year = pd.DataFrame({n: ev.yearly_pr_auc(o) for n, o in arms.items()})
by_year["persistence"] = ev.yearly_pr_auc(locked, "persistence")
by_year["no-skill"] = ev.scored(locked).groupby("year").y.mean().loc[by_year.index]
save_table(by_year, "pr_auc_by_year")

costs = ev.cost_table(arms)
save_table(costs, "cost_by_r")

adoption, savings = [], {}
for name, oof in arms.items():
    if name.startswith("locked"):
        continue
    checks, detail = ev.adoption_check(oof, locked)
    adoption.append({"arm": name, **{k: v for k, v in checks.items()}, **detail, "adopted": all(checks.values())})
    savings[name] = 100 * ev.block_bootstrap_mean((ev.daily_cost(locked, "p", R) - ev.daily_cost(oof, "p", R)).values)
save_table(pd.DataFrame(adoption).set_index("arm"), "adoption_rule")

vs_persistence = ev.daily_cost(locked, "persistence", R, "tuned") - ev.daily_cost(locked, "p", R)
boot_pers = 100 * ev.block_bootstrap_mean(vs_persistence.values)
pers_row = {"saving per 100 days": 100 * vs_persistence.mean(), "2.5%": np.percentile(boot_pers, 2.5), "97.5%": np.percentile(boot_pers, 97.5)}
save_table(pd.DataFrame([pers_row], index=["locked vs persistence, r=3"]), "locked_vs_persistence")

# calibration of the locked model and of the price-only forest and boosting
bins = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
cal = {}
for name in ["locked (price only, C=1)", "forest | price", "boosting | price"]:
    s = ev.scored(arms[name])
    g = s.groupby(pd.cut(s.p, bins), observed=True)
    cal[name] = pd.DataFrame({"days": g.size(), "mean predicted": g.p.mean(), "actual": g.y.mean()})
save_table(pd.concat(cal, axis=1), "calibration")

settings_tried = pd.DataFrame({"family": ["logistic", "random forest", "SVM", "gradient boosting"],
                               "settings tried (both feature sets)": [14, 54, 88, 44]})
save_table(settings_tried, "settings_tried", index=False)

# ------------------------------------------------------------------ permutation importance of the locked model
scored_years = list(ev.yearly_pr_auc(locked).index)
imp = {}
for yr, tr, va in folds:
    if yr not in scored_years:
        continue
    y = (fwd >= fwd.iloc[tr].quantile(0.80)).astype(float).where(fwd.notna())
    X = FEATURE_SETS["price only"]
    ok = X.iloc[tr].notna().all(axis=1) & y.iloc[tr].notna()
    model = logistic_model(PRICE_FEATURES, C=1.0).fit(X.iloc[tr][ok], y.iloc[tr][ok])
    r = permutation_importance(model, X.iloc[va], y.iloc[va], scoring="average_precision", n_repeats=10, random_state=42)
    imp[yr] = pd.Series(r.importances_mean, index=X.columns)
imp = pd.DataFrame(imp)
save_table(imp, "permutation_importance_locked")

# ------------------------------------------------------------------ figures for Part 1
fam_colors = {"locked": "black", "logistic": "#4c72b0", "forest": "#55a868", "SVM": "#c44e52", "boosting": "#8172b2"}

# walk-forward scheme
fig, ax = plt.subplots(figsize=(9, 4))
for i, (yr, tr, va) in enumerate(folds):
    ax.barh(i, df.index[tr[-1]].year + df.index[tr[-1]].dayofyear / 365 - 2010, left=2010, color="#9db4d6", height=0.6)
    ax.barh(i, df.index[va[-1]].year + df.index[va[-1]].dayofyear / 365 - (df.index[va[0]].year + df.index[va[0]].dayofyear / 365),
            left=df.index[va[0]].year + df.index[va[0]].dayofyear / 365, color="#4c72b0" if yr >= 2014 else "#bbbbbb", height=0.6)
ax.barh(len(folds), 2026.7 - 2024, left=2024, color="#c44e52", height=0.6)
ax.set_yticks(list(range(len(folds) + 1)))
ax.set_yticklabels([str(f[0]) for f in folds] + ["test (locked)"])
ax.invert_yaxis()
ax.set_xlabel("year")
ax.set_title("Purged expanding walk-forward folds (light blue = training, dark = validation, grey = history only)", fontsize=10)
save_fig(fig, "fig_folds")

# PR-AUC by year
fig, ax = plt.subplots(figsize=(9, 4.5))
for col, style in [("no-skill", dict(color="#bbbbbb", ls="--")), ("persistence", dict(color="#dd8452")),
                   ("locked (price only, C=1)", dict(color="black", lw=2.2)), ("forest | price", dict(color=fam_colors["forest"])),
                   ("SVM | price", dict(color=fam_colors["SVM"])), ("boosting | price", dict(color=fam_colors["boosting"]))]:
    ax.plot(by_year.index.astype(str), by_year[col], marker="o", label=col.replace(" | price", " (price only)"), **style)
ax.set_ylabel("PR-AUC"); ax.set_xlabel("scored validation year")
ax.set_title("PR-AUC by year (2020: volatility above anything in the training data)", fontsize=10)
ax.legend(fontsize=8, ncol=2)
save_fig(fig, "fig_pr_auc_by_year")

# cost saving against the locked model for each r
base = ev.cost_table({"locked": locked}).loc["locked"]
saving = (base - costs).drop(index=["persistence (tuned cutoff)", "locked (price only, C=1)"])
fig, ax = plt.subplots(figsize=(9, 4.5))
for name, row in saving.iterrows():
    fam, feats = [t.strip() for t in name.split("|")]
    ax.plot(range(len(row)), row.values, "o-" if feats == "extended" else "o--", color=fam_colors[fam], label=name)
ax.axhline(0, color="black", lw=1)
ax.set_xticks(range(len(base))); ax.set_xticklabels(base.index)
ax.set_ylabel("saving vs locked model (cost per 100 days)")
ax.set_title("Positive = cheaper than the locked model (solid = extended features, dashed = price only)", fontsize=10)
ax.legend(fontsize=7, ncol=2)
save_fig(fig, "fig_cost_vs_r")

# bootstrap distribution of the saving
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (title, dist) in zip(axes, [("locked vs persistence (r=3)", boot_pers), ("boosting, extended vs locked (r=3)", savings["boosting | extended"])]):
    ax.hist(dist, bins=60, color="#4c72b0", alpha=0.8)
    ax.axvline(0, color="black"); ax.axvline(np.percentile(dist, 2.5), color="red", ls="--"); ax.axvline(np.percentile(dist, 97.5), color="red", ls="--")
    ax.set_title(title, fontsize=10); ax.set_xlabel("saving per 100 days (positive = candidate cheaper)")
axes[0].set_ylabel("bootstrap resamples")
save_fig(fig, "fig_bootstrap_saving")

# calibration (reliability) of the locked model
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for name, color in [("locked (price only, C=1)", "black"), ("forest | price", fam_colors["forest"]), ("boosting | price", fam_colors["boosting"])]:
    c = cal[name]
    axes[0].plot(c["mean predicted"], c["actual"], "o-", color=color, label=name)
axes[0].plot([0, 1], [0, 1], "k:"); axes[0].set_xlabel("mean predicted probability"); axes[0].set_ylabel("actual share of high-volatility days")
axes[0].set_title("Calibration, validation years 2014-2023", fontsize=10); axes[0].legend(fontsize=8)
axes[1].bar(range(len(cal["locked (price only, C=1)"])), cal["locked (price only, C=1)"]["days"], color="#4c72b0")
axes[1].set_xticks(range(len(cal["locked (price only, C=1)"]))); axes[1].set_xticklabels([str(i) for i in cal["locked (price only, C=1)"].index], rotation=30, fontsize=8)
axes[1].set_title("Days per probability bin (locked model)", fontsize=10)
save_fig(fig, "fig_calibration")

# permutation importance of the locked model
fig, ax = plt.subplots(figsize=(6, 3.2))
imp.mean(axis=1).sort_values().plot.barh(ax=ax, xerr=imp.std(axis=1, ddof=1) / np.sqrt(imp.shape[1]), color="#4c72b0")
ax.set_xlabel("drop in PR-AUC when shuffled (mean of scored years, +-SE)")
ax.set_title("Locked model: permutation importance", fontsize=10)
save_fig(fig, "fig_permutation_importance")

summary["part1"] = {"main_results": main.round(4).to_dict("index"), "by_year": by_year.round(4).to_dict("index"),
                    "cost_by_r": costs.round(2).to_dict("index"), "adoption": pd.DataFrame(adoption).round(3).to_dict("records"),
                    "locked_vs_persistence_r3": {k: round(float(v), 2) for k, v in pers_row.items()},
                    "settings_tried": dict(zip(settings_tried.iloc[:, 0], settings_tried.iloc[:, 1])), "seed": 42}

# ------------------------------------------------------------------ Part 2: other pairs and equity indices
TEST_DATE = pd.Timestamp("2024-01-01")


def run_asset(series):
    X = price_features(series)
    f = forward_vol(series, H)
    ts = series.index.searchsorted(TEST_DATE)
    fl = list(purged_folds(series.index, range(2012, 2024), H, ts))
    assert series.index[fl[-1][2][-1]] < TEST_DATE
    oof = walk_forward_oof(X, partial(logistic_model, PRICE_FEATURES, C=1.0), f, fl, X["vol_20d"])
    return oof, X, f, fl


assets = {}
for name in ["USDNOK", *PAIRS, *INDICES]:
    s = load_pair(name)["close"]
    if s.index[-1] == pd.Timestamp.today().normalize():
        s = s.iloc[:-1]
    assets[name] = run_asset(s)
oofs = {n: a[0] for n, a in assets.items()}
assert abs(ev.summary(oofs["USDNOK"])["PR-AUC mean"] - 0.43766) < 1e-4

rows = {}
for name, oof in oofs.items():
    sc = ev.scored(oof)
    pm, pp = ev.yearly_pr_auc(oof), ev.yearly_pr_auc(oof, "persistence")
    sv = ev.daily_cost(oof, "persistence", R, "tuned") - ev.daily_cost(oof, "p", R)
    lo, hi = np.percentile(100 * ev.block_bootstrap_mean(sv.values), [2.5, 97.5])
    s = ev.summary(oof)
    alert = sc.p >= 1 / (1 + R)
    rows[name] = {"scored years": len(pm), "no-skill": sc.groupby("year").y.mean().loc[pm.index].mean(),
                  "persistence PR-AUC": pp.mean(), "model PR-AUC": s["PR-AUC mean"], "model pooled": s["PR-AUC pooled"], "Brier": s["Brier"],
                  "cost r=3 model": ev.cost_per_100(oof, "p", 3), "cost r=3 persistence": ev.cost_per_100(oof, "persistence", 3, "tuned"),
                  "saving": 100 * sv.mean(), "saving 2.5%": lo, "saving 97.5%": hi,
                  "cost r=4 model": ev.cost_per_100(oof, "p", 4), "cost r=4 persistence": ev.cost_per_100(oof, "persistence", 4, "tuned"),
                  "years model beats persistence": int((pm > pp).sum()), "mean p": sc.p.mean(), "actual rate": sc.y.mean(),
                  "alert precision": sc.y[alert].mean(), "alert recall": alert[sc.y == 1].mean()}
assets_table = pd.DataFrame(rows).T
save_table(assets_table, "pairs_and_indices")

fig, ax = plt.subplots(figsize=(10, 4))
assets_table[["no-skill", "persistence PR-AUC", "model PR-AUC"]].astype(float).plot.bar(ax=ax, color=["#bbbbbb", "#dd8452", "#4c72b0"], width=0.8)
ax.set_ylabel("mean PR-AUC, scored years"); plt.setp(ax.get_xticklabels(), rotation=0, fontsize=8)
ax.set_title("Locked model refitted on each asset (FX pairs and equity indices)", fontsize=10)
save_fig(fig, "fig_pairs")
summary["part2"] = assets_table.round(4).to_dict("index")


# ------------------------------------------------------------------ equity indices against implied volatility (step 26)
from src.data import IMPLIED_VOL, load_implied_vol

iv_rows = {}
for name in IMPLIED_VOL:
    s_close = load_pair(name)["close"]
    if s_close.index[-1] == pd.Timestamp.today().normalize():
        s_close = s_close.iloc[:-1]
    vix = load_implied_vol(name, s_close.index)
    Xi = price_features(s_close)[PRICE_FEATURES].join(vix)
    f_i = forward_vol(s_close, H)
    fl = list(purged_folds(s_close.index, range(2012, 2024), H, s_close.index.searchsorted(TEST_DATE)))
    vol20 = price_features(s_close)["vol_20d"]
    run_i = lambda cols, pers: walk_forward_oof(Xi[cols], partial(logistic_model, cols, C=1.0), f_i, fl, pers)
    o = {"price only": run_i(PRICE_FEATURES, vol20), "implied only": run_i(["vix_level"], vix),
         "price + implied": run_i(PRICE_FEATURES + ["vix_level"], vol20)}
    rank = {"persistence": (o["price only"], vol20), "implied-vol rule": (o["implied only"], vix)}
    for arm, (oo, _) in rank.items():
        yy = ev.yearly_pr_auc(oo, "persistence"); sc_ = ev.scored(oo)
        iv_rows[(name, arm)] = {"PR-AUC mean": yy.mean(), "SE": yy.std(ddof=1) / np.sqrt(len(yy)), "PR-AUC pooled": average_precision_score(sc_.y, sc_["persistence"]),
                                "cost r=3": ev.cost_per_100(oo, "persistence", 3, "tuned"), "cost r=4": ev.cost_per_100(oo, "persistence", 4, "tuned")}
    for arm in ["price only", "implied only", "price + implied"]:
        sm = ev.summary(o[arm])
        iv_rows[(name, arm)] = {"PR-AUC mean": sm["PR-AUC mean"], "SE": sm["SE"], "PR-AUC pooled": sm["PR-AUC pooled"], "Brier": sm["Brier"],
                                "cost r=3": ev.cost_per_100(o[arm], "p", 3), "cost r=4": ev.cost_per_100(o[arm], "p", 4)}
    src_ = lambda a: o["price only"] if a == "persistence" else o["implied only"] if a == "implied-vol rule" else o[a]
    dc = lambda a: ev.daily_cost(src_(a), "persistence", R, "tuned") if a in rank else ev.daily_cost(src_(a), "p", R)
    yr = lambda a: ev.yearly_pr_auc(src_(a), "persistence") if a in rank else ev.yearly_pr_auc(src_(a))
    for a, b in [("price only", "persistence"), ("implied-vol rule", "persistence"), ("price only", "implied only"),
                 ("implied only", "implied-vol rule"), ("price + implied", "price only"), ("price + implied", "implied only")]:
        sv = dc(b) - dc(a)
        lo, hi = np.percentile(100 * ev.block_bootstrap_mean(sv.values), [2.5, 97.5])
        iv_rows[(name, f"{a} vs {b}")] = {"saving r=3": 100 * sv.mean(), "saving 2.5%": lo, "saving 97.5%": hi,
                                           "years first better": int((yr(a) > yr(b)).sum()), "scored years": len(yr(a))}
iv_table = pd.DataFrame(iv_rows).T
save_table(iv_table, "implied_vol_benchmark")
arms_t7 = iv_table[iv_table["PR-AUC mean"].notna()][["PR-AUC mean", "SE", "PR-AUC pooled", "Brier", "cost r=3", "cost r=4"]]
save_table(arms_t7, "T7_implied_vol_arms")
h2h = iv_table[iv_table["saving r=3"].notna()].copy()
h2h["saving (95% interval)"] = [f"{r['saving r=3']:.1f} ({r['saving 2.5%']:.1f} to {r['saving 97.5%']:.1f})" for _, r in h2h.iterrows()]
h2h["interval excludes 0"] = (h2h["saving 2.5%"] > 0) | (h2h["saving 97.5%"] < 0)
h2h["years first better"] = h2h["years first better"].astype(int).astype(str) + "/" + h2h["scored years"].astype(int).astype(str)
save_table(h2h[["saving (95% interval)", "interval excludes 0", "years first better"]], "T7_implied_vol_head_to_head")
summary["implied_vol_benchmark"] = {f"{k[0]} | {k[1]}": v for k, v in iv_table.round(4).to_dict("index").items()}


# ------------------------------------------------------------------ T4 extras: ablation, HAR, GARCH, no-skill; onset PR-AUC (report requests)
from arch import arch_model
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# (a) one-feature ablation: logistic on log 20-day volatility only, theory cutoff
arms_extra = {"logistic, log 20-day volatility only": walk_forward_oof(
    X_price[["vol_20d"]], partial(logistic_model, ["vol_20d"], C=1.0), fwd, folds, persistence)}

# (b) HAR regression and GARCH(1,1) turned into probabilities exactly as pre-declared in BUILD_LOG step 14.
# They are benchmarks, not part of the final pipeline (src/). Folds 2014-2023, like step 14.
log_ret = np.log(close).diff()
Z = np.log(pd.DataFrame({"vol_1d": np.sqrt(252) * log_ret.abs().clip(lower=1e-4),
                         "vol_5d": X_price["vol_5d"], "vol_20d": X_price["vol_20d"]}))
log_fwd = np.log(fwd)
ret_pct = 100 * log_ret


def benchmark_oof(prob_fn):
    parts = []
    for yr, tr, va in folds:
        if yr < ev.SCORED_FROM:
            continue
        thr = fwd.iloc[tr].quantile(0.80)
        y_f = (fwd >= thr).astype(float).where(fwd.notna())
        parts.append(pd.DataFrame({"year": yr, "y": y_f.iloc[va].values, "p": prob_fn(tr, va, thr),
                                   "persistence": persistence.iloc[va].values}, index=df.index[va]))
    return pd.concat(parts)


def har_p(tr, va, thr):
    ok = Z.iloc[tr].notna().all(axis=1) & log_fwd.iloc[tr].notna()
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Z.iloc[tr][ok], log_fwd.iloc[tr][ok])
    sigma = (log_fwd.iloc[tr][ok] - model.predict(Z.iloc[tr][ok])).std()
    return norm.sf((np.log(thr) - model.predict(Z.iloc[va])) / sigma)


def garch_p(tr, va, thr):
    fit = arch_model(ret_pct.iloc[tr].dropna(), mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(disp="off")
    r_all = ret_pct.iloc[: va[-1] + 1].dropna()
    fixed = arch_model(r_all, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fix(fit.params)
    var_10d = fixed.forecast(horizon=H, start=r_all.index[20], reindex=False).variance.sum(axis=1)
    yhat = np.log(np.sqrt(252 / H * var_10d) / 100)
    sigma = (log_fwd.reindex(df.index[tr]) - yhat.reindex(df.index[tr])).dropna().std()
    return norm.sf((np.log(thr) - yhat.reindex(df.index[va]).values) / sigma)


arms_extra["HAR regression to probability"] = benchmark_oof(har_p)
arms_extra["GARCH(1,1) to probability"] = benchmark_oof(garch_p)
# reproduces the step 14 results (r = 4): HAR 0.426 / 0.624 / Brier 0.118 / cost 34.8; GARCH 0.410 / 0.610 / 0.121 / 35.3
for name, (m, pl, b, c) in {"HAR regression to probability": (0.426, 0.624, 0.118, 34.8), "GARCH(1,1) to probability": (0.410, 0.610, 0.121, 35.3)}.items():
    sm = ev.summary(arms_extra[name])
    assert abs(sm["PR-AUC mean"] - m) < 0.0015 and abs(sm["PR-AUC pooled"] - pl) < 0.0015 and abs(sm["Brier"] - b) < 0.0015, name
    assert abs(ev.cost_per_100(arms_extra[name], "p", 4) - c) < 0.06, name

t4_rows = {}
sc_l = ev.scored(locked)
base_rate_years = sc_l.groupby("year").y.mean().loc[ev.yearly_pr_auc(locked).index]
t4_rows["no-skill (predict the base rate)"] = {"PR-AUC mean": base_rate_years.mean(), "PR-AUC pooled": sc_l.y.mean(),
                                               "Brier": brier_score_loss(sc_l.y, np.full(len(sc_l), 0.20)), "cost r=3": np.nan}
t4_rows["never alert"] = {"cost r=3": 100 * R * sc_l.y.mean()}
t4_rows["always alert"] = {"cost r=3": 100 * (1 - sc_l.y.mean())}
yp = ev.yearly_pr_auc(locked, "persistence")
t4_rows["persistence (20-day volatility, tuned cutoff)"] = {
    "PR-AUC mean": yp.mean(), "SE": yp.std(ddof=1) / np.sqrt(len(yp)), "PR-AUC pooled": average_precision_score(sc_l.y, sc_l["persistence"]),
    "cost r=3": ev.cost_per_100(locked, "persistence", R, "tuned")}
for name, o in {**arms_extra, **arms}.items():
    sm = ev.summary(o)
    t4_rows[name] = {"PR-AUC mean": sm["PR-AUC mean"], "SE": sm["SE"], "PR-AUC pooled": sm["PR-AUC pooled"], "Brier": sm["Brier"],
                     "cost r=3": ev.cost_per_100(o, "p", R)}
t4 = pd.DataFrame(t4_rows).T[["PR-AUC mean", "SE", "PR-AUC pooled", "Brier", "cost r=3"]]
save_table(t4, "T4_models_r3")

# onset PR-AUC: pooled over 2014-2023 days where 20-day volatility is below the fold's training 80th percentile
thr20 = {yr: X_price["vol_20d"].iloc[tr].quantile(0.80) for yr, tr, va in folds}


def onset_pooled(o, col="p"):
    s_ = ev.scored(o)
    mask = (X_price["vol_20d"].loc[s_.index] < s_.year.map(thr20)).values
    return average_precision_score(s_.y[mask], s_[col][mask]), int(mask.sum()), int(s_.y[mask].sum())


onset_rows = {}
for name, o in {"persistence (20-day volatility)": (locked, "persistence"), **{k: (v, "p") for k, v in {**arms_extra, **arms}.items()}}.items():
    oo, col = (o if isinstance(o, tuple) else (o, "p"))
    pr_on, n_on, pos_on = onset_pooled(oo, col)
    onset_rows[name] = {"onset pooled PR-AUC": pr_on, "onset days": n_on, "onset positives": pos_on, "onset rate (no-skill)": pos_on / n_on}
onset = pd.DataFrame(onset_rows).T
save_table(onset, "onset_pr_auc")
assert abs(onset.loc["locked (price only, C=1)", "onset pooled PR-AUC"] - 0.370) < 0.002      # step 12 / 14: 0.370
summary["t4_models_r3"] = t4.round(4).to_dict("index")
summary["onset_pr_auc"] = onset.round(4).to_dict("index")

# ------------------------------------------------------------------ F1: USD/NOK and 20-day volatility, high-volatility days shaded
label = pd.Series(np.nan, index=df.index)
for yr, tr, va in folds:
    label.iloc[va] = (fwd.iloc[va] >= fwd.iloc[tr].quantile(0.80)).astype(float).values
test_date = df.index[test_start]
fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
axes[0].plot(close, color="#4c72b0", lw=1)
axes[0].set_ylabel("USD/NOK close")
axes[1].plot(X_price["vol_20d"], color="black", lw=0.9)
axes[1].fill_between(df.index, 0, X_price["vol_20d"].max() * 1.05, where=(label == 1).values, step="mid", color="#c44e52", alpha=0.25,
                     label="high-volatility days (label: next 10 days above the fold cutoff)")
axes[1].set_ylabel("20-day realized volatility"); axes[1].set_ylim(0, X_price["vol_20d"].max() * 1.05)
for ax in axes:
    ax.axvspan(test_date, df.index[-1], color="#999999", alpha=0.35, lw=0)
    for a_, b_ in [("2014-06-01", "2015-12-31"), ("2020-02-15", "2020-06-30"), ("2022-02-01", "2022-12-31")]:
        ax.axvspan(pd.Timestamp(a_), pd.Timestamp(b_), color="#e8c26a", alpha=0.18, lw=0)
for text, when in [("2014-15\noil collapse", "2014-12-15"), ("2020\nCOVID", "2020-04-20"), ("2022\nrate shock", "2022-07-01")]:
    axes[0].annotate(text, (pd.Timestamp(when), close.max() * 0.98), ha="center", va="top", fontsize=8)
axes[0].annotate("test set (locked)", (test_date + (df.index[-1] - test_date) / 2, close.max() * 0.98), ha="center", va="top", fontsize=8)
axes[1].legend(loc="upper left", fontsize=8)
axes[0].set_title("USD/NOK, 2010 to 2026 (grey: locked test period; shading in the lower panel only for validation years 2012-2023)", fontsize=9)
save_fig(fig, "F1_usdnok_volatility")

# ------------------------------------------------------------------ stress test (step 22)
st_run = stress_test(close, X_price, fwd)
window, cutoff, prob, alert, Xw, yw = st_run.window, st_run.cutoff, st_run.prob, st_run.alert, st_run.X_w, st_run.y_w
yv = yw.values
first_high = yw.index[yv == 1][0]
st_rows = {}
for n in alert:
    a = alert[n].values
    score = prob[n].values if n in prob else Xw["vol_20d"].values
    fa = Xw.index[a][0] if a.any() else None
    st_rows[n] = {"PR-AUC": average_precision_score(yv, score), "cost r=3": 100 * ev.alert_cost(yv, a, 3) / len(yv),
                  "cost r=4": 100 * ev.alert_cost(yv, (prob[n] >= 0.2).values if n in prob else a, 4) / len(yv),
                  "first alert": str(fa.date()) if fa is not None else "none", "first high-vol day": str(first_high.date()),
                  "recall": a[yv == 1].mean(), "precision": yv[a].mean(),
                  "mean predicted": prob[n].mean() if n in prob else np.nan, "highest p": prob[n].max() if n in prob else np.nan,
                  "Brier": brier_score_loss(yv, prob[n]) if n in prob else np.nan}
st_rows["no information"] = {"PR-AUC": yv.mean(), "cost r=3": 100 * R * yv.mean()}
st = pd.DataFrame(st_rows).T
save_table(st, "stress_test")
assert abs(st.loc["logistic", "PR-AUC"] - 0.488) < 0.002

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
axes[0].plot(close[window], color="#4c72b0"); axes[0].set_ylabel("USD/NOK")
ax2 = axes[0].twinx(); ax2.plot(df["brent"][window], color="#dd8452"); ax2.set_ylabel("Brent, USD"); ax2.grid(False)
axes[1].plot(fwd[window], color="black", lw=1, label="forward 10-day volatility")
axes[1].axhline(cutoff, color="red", ls="--", label=f"frozen cutoff {cutoff:.3f}")
axes[1].fill_between(yw.index, 0, fwd[window].max(), where=yv == 1, color="red", alpha=0.08); axes[1].legend(loc="upper left")
for n, c in zip(prob, ["#4c72b0", "#55a868", "#8172b2"]):
    axes[2].plot(prob[n], label=n, color=c, lw=1.2)
axes[2].axhline(1 / (1 + R), color="black", ls=":"); axes[2].set_ylabel("predicted probability"); axes[2].legend(loc="upper left")
axes[0].set_title("Stress test: models trained before June 2014 and frozen", fontsize=10)
save_fig(fig, "fig_stress_test")

# two-panel version used as Figure 4 in the report (same data, forward volatility and probabilities only)
fig, axes = plt.subplots(2, 1, figsize=(11, 6.1), sharex=True)
axes[0].plot(fwd[window], color="black", lw=1, label="forward 10-day volatility")
axes[0].axhline(cutoff, color="red", ls="--", label=f"frozen cutoff {cutoff:.3f}")
axes[0].fill_between(yw.index, 0, fwd[window].max(), where=yv == 1, color="red", alpha=0.08)
axes[0].set_ylabel("annualised"); axes[0].legend(loc="upper left")
for n, c in zip(prob, ["#4c72b0", "#55a868", "#8172b2"]):
    axes[1].plot(prob[n], label=n, color=c, lw=1.2)
axes[1].axhline(1 / (1 + R), color="black", ls=":"); axes[1].set_ylabel("predicted probability"); axes[1].legend(loc="upper left")
save_fig(fig, "fig_stress_test_2panel")
summary["stress_test"] = st.round(4).to_dict("index")

# ------------------------------------------------------------------ provenance
save_table(pd.DataFrame([
    ["r = 3 headline", "chosen after seeing the 2014-2023 validation results (with the professor's agreement), not before", "BUILD_LOG step 20"],
    ["random forest", "second tuning round (max_features, max_samples) added after external feedback; 54 settings in total", "step 20c"],
    ["one-SE rule", "gave degenerate picks (constant forest, smoothest SVM corner): paired-SE diagnostic and best-mean arms added afterwards, labelled as additions", "steps 20a-20d"],
    ["SVM class weights", "balanced class weights added after the unweighted round failed (ties at -1, unstable Platt slope); both rounds reported", "step 20d"],
    ["SVM calibration", "Platt scaling uses contiguous, unpurged internal folds (limitation)", "step 20d"],
    ["adoption rule, criterion 2", "almost impossible to pass with 7 scored years; no model passes it, so the locked logistic stays", "step 20"],
    ["boosting early stopping", "chronological hold-out instead of the lecture's random hold-out (declared before running)", "step 20e"],
    ["pairs notebook", "uses the Part 1 folds, not the '2010-2018 training' wording of the first step 21 plan", "step 21"],
    ["implied-volatility benchmark", "added after seeing the equity-index result of step 23, logged as step 26 before running", "step 26"],
    ["stress test", "window stays inside the training range of volatility, so the extrapolation expectation could not be tested", "step 22"],
], columns=["item", "what happened", "where logged"]), "deviations", index=False)

summary["seeds"] = {"models": 42, "bootstrap": 42, "block_length_days": 60, "n_bootstrap": 10000, "permutation_repeats": 10}
if (TAB / "test_set_result.json").exists():                    # written once by scripts/read_test_set.py
    summary["test_set"] = json.loads((TAB / "test_set_result.json").read_text())
(TAB / "results_summary.json").write_text(json.dumps(summary, indent=1, default=str))
print("assets written to figures/ and tables/")
