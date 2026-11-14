"""Metrics: PR-AUC per year, expected cost of alerts, block bootstrap, and the pre-declared adoption rule."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

SCORED_FROM = 2014       # earlier folds only supply history
MIN_POSITIVES = 10       # a year is scored only if it has at least this many high-volatility days
R_VALUES = [1, 2, 3, 4, 5, 10]
HEADLINE_R = 3


def scored(oof):
    return oof[oof.year >= SCORED_FROM]


def yearly_pr_auc(oof, col="p"):
    """PR-AUC for each scored validation year that has enough high-volatility days."""
    return pd.Series({yr: average_precision_score(g.y, g[col]) for yr, g in scored(oof).groupby("year")
                      if g.y.sum() >= MIN_POSITIVES})


def alert_cost(y, alert, r):
    """Expected cost: a false alarm costs 1, a missed high-volatility day costs r."""
    return ((alert == 1) & (y == 0)).sum() + r * ((alert == 0) & (y == 1)).sum()


def best_cutoff(y, s, r):
    """The cutoff on score s with the lowest cost, searched over the score's own quantiles (or 'never alert')."""
    grid = np.r_[np.unique(np.quantile(s, np.linspace(0, 1, 401))), np.inf]
    return grid[int(np.argmin([alert_cost(y, (s >= c).astype(int), r) for c in grid]))]


def daily_cost(oof, col, r, cutoff="theory"):
    """Cost of each scored day. cutoff='theory' alerts when p >= 1/(1+r); cutoff='tuned' picks, for each year,
    the cheapest cutoff on the earlier years' predictions only (used for persistence, which has no probabilities)."""
    parts = []
    for yr in range(SCORED_FROM, int(oof.year.max()) + 1):
        past, now = oof[oof.year < yr], oof[oof.year == yr]
        c = best_cutoff(past.y.values, past[col].values, r) if cutoff == "tuned" else 1 / (1 + r)
        alert = now[col].values >= c
        y = now.y.values
        parts.append(pd.Series(np.where(alert & (y == 0), 1.0, 0.0) + np.where(~alert & (y == 1), float(r), 0.0),
                               index=now.index))
    return pd.concat(parts)


def cost_per_100(oof, col, r, cutoff="theory"):
    return 100 * daily_cost(oof, col, r, cutoff).mean()


def summary(oof):
    """One row of headline numbers for a probability model."""
    pr = yearly_pr_auc(oof)
    v = scored(oof)
    return {"PR-AUC mean": pr.mean(), "SE": pr.std(ddof=1) / np.sqrt(len(pr)),
            "PR-AUC pooled": average_precision_score(v.y, v.p), "Brier": brier_score_loss(v.y, v.p),
            f"cost r={HEADLINE_R}": cost_per_100(oof, "p", HEADLINE_R)}


def cost_table(oofs):
    """Cost per 100 days at each r. `oofs` maps a name to out-of-fold predictions (theory cutoff);
    persistence (20-day vol, tuned cutoff) is added as the reference row."""
    first = next(iter(oofs.values()))
    rows = {"persistence (tuned cutoff)": {f"r={r}": cost_per_100(first, "persistence", r, "tuned") for r in R_VALUES}}
    for name, oof in oofs.items():
        rows[name] = {f"r={r}": cost_per_100(oof, "p", r) for r in R_VALUES}
    return pd.DataFrame(rows).T


def one_se_choice(yearly, simplest_first):
    """One-standard-error rule (Lecture 7): the simplest setting whose mean PR-AUC is within one standard
    error of the best. `yearly` maps setting -> per-year PR-AUC; `simplest_first` orders the settings."""
    means = np.array([yearly[k].mean() for k in simplest_first])
    top = int(np.argmax(means))
    se = yearly[simplest_first[top]].std(ddof=1) / np.sqrt(len(yearly[simplest_first[top]]))
    pick = int(np.argmax(means >= means[top] - se))          # first (simplest) setting within one SE of the best
    return simplest_first[pick], simplest_first[top], se


def paired_se_table(yearly, settings):
    """Diagnostic added after the fact: for each setting, the mean per-year PR-AUC difference to the best setting
    and its standard error. Years move together, so this SE is much smaller than the plain one-SE rule's."""
    means = [yearly[k].mean() for k in settings]
    best = yearly[settings[int(np.argmax(means))]]
    rows = []
    for k in settings:
        d = yearly[k] - best
        se = d.std(ddof=1) / np.sqrt(len(d))
        rows.append({"setting": str(k), "mean PR-AUC": yearly[k].mean(), "diff to best": d.mean(), "paired SE": se,
                     "within 1 paired SE": bool(d.mean() >= -se)})
    return pd.DataFrame(rows).set_index("setting")


def block_bootstrap_mean(d, block=60, n_boot=10_000, seed=42):
    """Moving-block bootstrap of the mean of d (blocks keep the day-to-day dependence in the costs)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(d)
    n_blocks = int(np.ceil(len(d) / block))
    starts = rng.integers(0, len(d) - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :len(d)]
    return d[idx].mean(axis=1)


def adoption_check(candidate, locked, r=HEADLINE_R):
    """The adoption rule fixed in BUILD_LOG step 20. A candidate replaces the locked model only if
    (1) fold-mean and pooled PR-AUC are both higher, (2) it is cheaper at r with a 60-day block-bootstrap
    interval of the saving that excludes zero, (3) it beats the locked model in more than half the scored years."""
    pc, pl = yearly_pr_auc(candidate), yearly_pr_auc(locked)
    sc, sl = summary(candidate), summary(locked)
    saving = daily_cost(locked, "p", r) - daily_cost(candidate, "p", r)          # positive = candidate cheaper
    lo, hi = np.percentile(100 * block_bootstrap_mean(saving.values), [2.5, 97.5])
    wins = int((pc > pl).sum())
    checks = {
        "1. mean and pooled PR-AUC both higher": bool(sc["PR-AUC mean"] > sl["PR-AUC mean"] and sc["PR-AUC pooled"] > sl["PR-AUC pooled"]),
        f"2. cheaper at r={r}, interval excludes 0": bool(lo > 0),
        "3. better in more than half the years": bool(wins > len(pc) / 2),
    }
    detail = {"saving per 100 days": 100 * saving.mean(), "2.5%": lo, "97.5%": hi, "years better": f"{wins}/{len(pc)}"}
    return checks, detail


def adoption_report(candidates, locked, r=HEADLINE_R):
    """Print the adoption rule for each candidate (name -> out-of-fold predictions) against the locked model."""
    print(f"Adoption rule against the locked model (r={r}):\n")
    for name, o in candidates.items():
        checks, detail = adoption_check(o, locked, r)
        print(name)
        for k, v in checks.items():
            print(f"   {'PASS' if v else 'fail'}  {k}")
        print("   ", {k: v if isinstance(v, str) else round(float(v), 2) for k, v in detail.items()})
        print(f"   -> {'ADOPT' if all(checks.values()) else 'keep the locked model'}\n")
