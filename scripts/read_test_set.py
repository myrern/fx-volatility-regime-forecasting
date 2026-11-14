"""The single read of the locked test set (BUILD_LOG step 24). Run once, with --confirm, after everything else is final.

Model: locked logistic regression (price features, C=1), fitted once on rows with t+10 trading days before 2024-01-01.
Label cutoff: 80th percentile of forward volatility in those rows. Test rows: 2024-01-01 onward with a defined label.
Metrics at r=3: PR-AUC against no-skill and persistence, cost per 100 days (model alert at p >= 0.25, persistence at the
cutoff tuned on the 2014-2023 validation predictions, never alert, always alert), Brier, alert counts, 60-day block
bootstrap (10,000 resamples, seed 42) intervals. Nothing is tuned and the model is never changed after this.
"""
import argparse
import hashlib
import json
import sys
from functools import partial
from pathlib import Path

sys.path.append(".")
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from src import evaluation as ev
from src.data import PROCESSED_DIR
from src.features import PRICE_FEATURES, price_features
from src.models import logistic_model
from src.validation import forward_vol, purged_folds, walk_forward_oof

EXPECTED_SHA = "8ab0bd78f404a67e7eba17c367c2fbfaf3310fc3c529d87507ec9bcdedcc2075"   # as logged in step 24
H, R = 10, ev.HEADLINE_R
parser = argparse.ArgumentParser()
parser.add_argument("--confirm", action="store_true", help="really open the test set (once)")
if not parser.parse_args().confirm:
    sys.exit("Refusing to run: the test set is read exactly once. Re-run with --confirm.")
out = Path("tables/test_set_result.json")
if out.exists():
    sys.exit(f"{out} exists: the test set has already been read. Not reading it again.")

path = PROCESSED_DIR / "merged.parquet"
assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED_SHA, "data file differs from the one logged in step 24"
df = pd.read_parquet(path)
close = df["usdnok_close"]
X = price_features(close)[PRICE_FEATURES]
fwd = forward_vol(close, H)
test_start = df.index.searchsorted(pd.Timestamp("2024-01-01"))

# validation predictions (2012-2023) only to tune the persistence cutoff, exactly as in the notebooks
folds = list(purged_folds(df.index, range(2012, 2024), H, test_start))
oof = walk_forward_oof(X, partial(logistic_model, PRICE_FEATURES, C=1.0), fwd, folds, price_features(close)["vol_20d"])
sc = ev.scored(oof)
pers_cut = ev.best_cutoff(sc.y.values, sc["persistence"].values, R)

train = np.arange(0, test_start - H)
cutoff = fwd.iloc[train].quantile(0.80)
y_all = (fwd >= cutoff).astype(float).where(fwd.notna())
ok = X.iloc[train].notna().all(axis=1) & y_all.iloc[train].notna()
model = logistic_model(PRICE_FEATURES, C=1.0).fit(X.iloc[train][ok], y_all.iloc[train][ok])

test = np.arange(test_start, len(df))
keep = X.iloc[test].notna().all(axis=1).values & y_all.iloc[test].notna().values
rows = test[keep]
y = y_all.iloc[rows].values
p = model.predict_proba(X.iloc[rows])[:, 1]
vol20 = X.iloc[rows]["vol_20d"].values

alert_m, alert_p = p >= 1 / (1 + R), vol20 >= pers_cut
cost = lambda a: 100 * ev.alert_cost(y, a, R) / len(y)
rng = np.random.default_rng(42)
block, n_boot = 60, 10_000
starts = rng.integers(0, len(y) - block + 1, size=(n_boot, int(np.ceil(len(y) / block))))
idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :len(y)]
boot_pr = np.array([average_precision_score(y[i], p[i]) if y[i].sum() else np.nan for i in idx])
day_cost = lambda a: np.where(a & (y == 0), 1.0, 0.0) + np.where(~a & (y == 1), float(R), 0.0)
boot_saving = 100 * (day_cost(alert_p) - day_cost(alert_m))[idx].mean(axis=1)

result = {
    "test rows": int(len(y)), "first": str(df.index[rows[0]].date()), "last": str(df.index[rows[-1]].date()),
    "label cutoff": float(cutoff), "high-vol days": int(y.sum()), "no-skill PR-AUC": float(y.mean()),
    "PR-AUC model": float(average_precision_score(y, p)), "PR-AUC persistence": float(average_precision_score(y, vol20)),
    "PR-AUC model interval": [float(np.nanpercentile(boot_pr, 2.5)), float(np.nanpercentile(boot_pr, 97.5))],
    "Brier": float(brier_score_loss(y, p)), "mean predicted": float(p.mean()),
    "cost r=3 model": cost(alert_m), "cost r=3 persistence": cost(alert_p), "persistence cutoff": float(pers_cut),
    "cost r=3 never alert": float(100 * R * y.mean()), "cost r=3 always alert": float(100 * (1 - y.mean())),
    "saving vs persistence": float(100 * (day_cost(alert_p) - day_cost(alert_m)).mean()),
    "saving interval": [float(np.percentile(boot_saving, 2.5)), float(np.percentile(boot_saving, 97.5))],
    "alerts": int(alert_m.sum()), "hits": int((alert_m & (y == 1)).sum()), "missed": int((~alert_m & (y == 1)).sum()),
}
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dates = df.index[rows]
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].plot(dates, fwd.iloc[rows].values, color="black", lw=1, label="forward 10-day volatility")
axes[0].axhline(cutoff, color="red", ls="--", label=f"label cutoff {cutoff:.3f}")
axes[0].fill_between(dates, 0, np.nanmax(fwd.iloc[rows].values), where=y == 1, color="red", alpha=0.15)
axes[0].set_ylabel("annualised"); axes[0].legend(loc="upper right")
axes[1].plot(dates, p, color="#4c72b0", label="locked model: probability of a high-volatility regime")
axes[1].axhline(1 / (1 + R), color="black", ls=":", label="alert level 0.25 (r=3)")
axes[1].set_ylabel("probability"); axes[1].legend(loc="upper right")
axes[0].set_title("Locked test set, USD/NOK (read once)", fontsize=10)
fig.tight_layout(); Path("figures").mkdir(exist_ok=True); fig.savefig("figures/fig_test_set.png", dpi=220)

Path("tables").mkdir(exist_ok=True)
out.write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
