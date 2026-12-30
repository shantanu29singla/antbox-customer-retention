import pandas as pd

from src.churn_model import recency_baseline


def test_baseline_learns_only_from_training_rows():
    train = pd.DataFrame({"recency_days": [10, 20, 200, 300], "churned": [0, 1, 1, 1]})
    test = pd.DataFrame({"recency_days": [15, 250], "churned": [1, 0]})

    assert recency_baseline(train, test).tolist() == [0.5, 1.0]
