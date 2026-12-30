import pandas as pd

from src.uncertainty import bootstrap_profit, profit_grid


def customers():
    return pd.DataFrame({"customer_id": [1, 2], "recency_days": [10, 20], "p_churn": [0.9, 0.9],
                         "spend_90": [1000.0, 1000.0], "churned": [1, 1]})


def test_same_seed_gives_the_same_ranges():
    assert bootstrap_profit(customers(), samples=5).equals(bootstrap_profit(customers(), samples=5))


def test_list_stays_fixed_when_the_true_save_rate_is_lower():
    grid = profit_grid(customers(), [0.01, 0.25], [0.30])
    assert round(grid.loc[0.30, 0.01], 2) == 0.01 * 0.30 * 2000 - 30
    assert grid.loc[0.30, 0.25] == 0.25 * 0.30 * 2000 - 30
