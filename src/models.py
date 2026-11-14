"""Model factories. Each returns an unfitted scikit-learn Pipeline, so scaling is fitted on training data only."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Volatility-type columns are right-skewed, so they enter on a log scale (Lecture 3)
LOG_COLUMNS = {"vol_5d", "vol_20d", "ovx_level", "vix_level"}


def log_and_scale(columns):
    """Steps shared by the logistic regression and the SVM: log of the volatility columns, then standardise.
    Scaling matters most for the SVM, whose kernel works on distances (Lecture 11, Pitfall 1)."""
    log_cols = [c for c in columns if c in LOG_COLUMNS]
    log_transform = ColumnTransformer(
        [("log", FunctionTransformer(np.log, feature_names_out="one-to-one"), log_cols)],
        remainder="passthrough",
    )
    return [log_transform, StandardScaler()]


def logistic_model(columns, C=1.0):
    """Log transform of the volatility columns, standardise, L2-regularised logistic regression."""
    return make_pipeline(*log_and_scale(columns), LogisticRegression(C=C, max_iter=1000, random_state=42))


def svm_model(columns, kernel="rbf", C=1.0, gamma="scale", class_weight=None):
    """Support vector machine (Lecture 11). The SVM outputs a signed distance, not a probability, so Platt
    scaling is added with CalibratedClassifierCV (the lecture's replacement for probability=True), because
    the cost rule needs probabilities. Platt scaling is monotone, so the ranking is the SVM's own.
    class_weight='balanced' keeps the SVM's ranking among the many 'not high' days (see BUILD_LOG step 20d); the
    Platt step then restores honest probabilities."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import SVC
    svc = SVC(kernel=kernel, C=C, gamma=gamma, class_weight=class_weight)
    return make_pipeline(*log_and_scale(columns), CalibratedClassifierCV(svc, method="sigmoid", cv=5, ensemble=False))


def random_forest_model(min_samples_leaf, max_depth=None, n_estimators=300, max_features="sqrt", max_samples=None):
    """Random forest (Lecture 10). No scaling or log transform: trees only compare values, so monotone
    transforms change nothing. No class weights, so the probabilities stay on the true base rate.
    max_features = how many features each split may look at (low = less alike trees);
    max_samples = share of days each tree is grown on (None = a full-size bootstrap)."""
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, max_depth=max_depth,
                                  max_features=max_features, max_samples=max_samples, random_state=42, n_jobs=1)


class ChronologicalBoosting:
    """HistGradientBoostingClassifier whose tree count is chosen on the LAST part of the training rows (Lecture 12's
    early stopping, but in time order). Early stopping with a random hold-out would be too optimistic, because
    neighbouring days share 9 of 10 target days. Fit on the first (1 - holdout) of the rows, find the number of trees
    with the lowest log-loss on the later rows (after a purge of `purge` rows), then refit on all rows with that number.
    Rows must be in time order (they are, in walk_forward_oof)."""

    def __init__(self, holdout=0.2, purge=10, max_iter=2000, **params):
        self.holdout, self.purge, self.max_iter, self.params = holdout, purge, max_iter, params

    def fit(self, X, y):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.metrics import log_loss
        y = np.asarray(y)
        cut = int(len(X) * (1 - self.holdout))
        early = HistGradientBoostingClassifier(max_iter=self.max_iter, early_stopping=False, random_state=42, **self.params)
        early.fit(X.iloc[:cut], y[:cut])
        val_X, val_y = X.iloc[cut + self.purge:], y[cut + self.purge:]
        losses = [log_loss(val_y, p[:, 1], labels=[0, 1]) for p in early.staged_predict_proba(val_X)]
        self.n_iter_ = int(np.argmin(losses)) + 1
        self.model_ = HistGradientBoostingClassifier(max_iter=self.n_iter_, early_stopping=False, random_state=42, **self.params)
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def boosting_model(learning_rate=0.05, max_depth=4, stopping="chronological", **params):
    """Gradient boosting (Lecture 12). No scaling or log transform: trees only compare values. The number of trees is
    never tuned: it is chosen by early stopping with a budget of 2000 trees. stopping='chronological' uses the last
    20% of the training rows; stopping='builtin' is the lecture's early_stopping=True (random 10% hold-out)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    if stopping == "builtin":
        return HistGradientBoostingClassifier(learning_rate=learning_rate, max_depth=max_depth, max_iter=2000,
                                              early_stopping=True, random_state=42, **params)
    return ChronologicalBoosting(learning_rate=learning_rate, max_depth=max_depth, **params)
