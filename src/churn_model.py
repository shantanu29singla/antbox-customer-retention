"""Two ways to score churn risk: a recency rule and a logistic regression."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.customer_features import FEATURES

RECENCY_BINS = [-1, 30, 60, 90, 180, 365]


def recency_baseline(train, test):
    """Churn probability = past churn rate of customers with similar recency."""
    groups = pd.cut(train["recency_days"], RECENCY_BINS)
    rates = train.groupby(groups, observed=False)["churned"].mean()
    # A recency group with no training customers gets the overall churn rate.
    rates = rates.fillna(train["churned"].mean())
    return pd.cut(test["recency_days"], RECENCY_BINS).map(rates).astype(float).to_numpy()


def prepare(table):
    """Log-scale the counts and amounts, so very large buyers do not dominate."""
    x = table[FEATURES].astype(float).copy()
    skewed = [c for c in FEATURES if c != "is_uk"]
    x[skewed] = np.log1p(x[skewed].clip(lower=0))
    return x


def fit_logistic(train):
    """Regularised (L2) logistic regression with standard settings, not tuned."""
    # Scaling puts all inputs on one scale, so the penalty treats them fairly.
    # It is fitted inside the pipeline, on training rows only.
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    return model.fit(prepare(train), train["churned"])


def feature_weights(model):
    """Positive weight raises churn risk, negative weight lowers it."""
    weights = pd.DataFrame({"feature": FEATURES, "weight": model[-1].coef_[0]})
    return weights.sort_values("weight", key=abs, ascending=False)
