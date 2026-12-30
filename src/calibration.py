"""Make predicted churn chances honest, using an out-of-time calibration window."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.churn_model import fit_logistic, prepare


def expected_calibration_error(actual, probability, bins=10):
    """Average gap between predicted and actual churn rate, weighted by bin size."""
    actual, probability = np.asarray(actual, float), np.asarray(probability, float)
    group = np.minimum((probability * bins).astype(int), bins - 1)
    return sum(abs(probability[group == b].mean() - actual[group == b].mean()) * (group == b).mean()
               for b in np.unique(group))


def log_odds(probability):
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_platt(probability, actual):
    """A two-number correction: shift and stretch the log-odds."""
    model = LogisticRegression(C=1e6).fit(log_odds(probability), actual)
    return lambda p: model.predict_proba(log_odds(p))[:, 1]


def fit_isotonic(probability, actual):
    """A flexible correction that only keeps the order non-decreasing."""
    model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(probability, actual)
    return model.predict


def calibrate_split(train, test):
    """Fit on older windows, calibrate on the latest earlier one, predict the test window.

    Returns {method: probabilities}, or None if there is only one earlier window.
    """
    latest = train["cutoff"].max()
    # The correction is learned on a window the model did not train on,
    # which is still earlier than the test window.
    older, holdout = train[train["cutoff"] < latest], train[train["cutoff"] == latest]
    if older.empty:
        return None
    model = fit_logistic(older)
    held = model.predict_proba(prepare(holdout))[:, 1]
    raw = model.predict_proba(prepare(test))[:, 1]
    return {"uncalibrated": raw,
            "platt": fit_platt(held, holdout["churned"])(raw),
            "isotonic": fit_isotonic(held, holdout["churned"])(raw)}
