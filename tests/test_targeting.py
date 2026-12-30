import pandas as pd

from src.targeting import compare, expected_value, select


def customers():
    return pd.DataFrame({
        "customer_id": [1, 2, 3],
        "recency_days": [300, 20, 40],
        "p_churn": [0.9, 0.5, 0.8],
        "spend_90": [0.0, 1000.0, 100.0],
        "churned": [1, 1, 0],
    })


def test_expected_value_formula():
    assert expected_value(customers()).round(2).tolist() == [-15.0, 22.5, -9.0]


def test_only_positive_expected_value_is_targeted():
    assert select(customers(), "C. Expected value")["customer_id"].tolist() == [2]


def test_budget_limits_the_number_targeted():
    assert len(select(customers(), "B. Churn only", budget=30)) == 2


def test_profit_counts_only_customers_who_actually_left():
    result = compare(customers(), budget=15).set_index("policy")
    assert result.loc["A. Recency", "net_profit"] == -15.0
    assert result.loc["C. Expected value", "net_profit"] == 0.25 * 0.30 * 1000 - 15
