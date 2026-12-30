import pandas as pd

from src.slices import slice_table


def test_each_pair_of_groups_covers_everyone_once():
    customers = pd.DataFrame({"customer_id": [1, 2, 3, 4], "recency_days": [1, 2, 3, 4],
                              "p_churn": [0.9, 0.2, 0.8, 0.3], "churned": [1, 0, 1, 0],
                              "spend_90": [500.0] * 4, "spend_180": [100.0, 200.0, 300.0, 9000.0],
                              "orders_365": [1, 2, 1, 5], "is_uk": [1, 1, 0, 1]})
    sizes = slice_table(customers).set_index("group")["customers"]
    assert sizes["wholesale"] == 1
    for first, second in [("wholesale", "retail"), ("single order", "repeat"), ("UK", "international")]:
        assert sizes[first] + sizes[second] == 4
