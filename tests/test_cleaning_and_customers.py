import pandas as pd

from src.cleaning import clean_transactions
from src.customer_features import apply_cancellations, build_customer_table


def ledger(*rows):
    columns = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Customer ID", "Country"]
    frame = pd.DataFrame(rows, columns=columns)
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"])
    return frame.assign(Price=2.0)


def test_each_row_is_removed_once_and_totals_add_up():
    data = ledger(
        ("1", "22087", 5, "2011-01-01", 1, "France"),
        ("2", "POST", 1, "2011-01-01", None, "France"),  # two problems, one removal
        ("3", "POST", 1, "2011-01-01", 1, "France"),
    )
    clean, waterfall = clean_transactions(data, data.iloc[:0])

    assert len(clean) == 1
    assert waterfall["rows"].iloc[:-1].sum() == waterfall["rows"].iloc[-1]
    assert waterfall["revenue"].iloc[:-1].sum() == waterfall["revenue"].iloc[-1]


def test_fully_cancelled_order_is_not_the_last_purchase():
    data = ledger(
        ("1", "22087", 5, "2011-01-01", 1, "France"),
        ("2", "22088", 9, "2011-03-01", 1, "Spain"),
        ("C3", "22088", -9, "2011-03-02", 1, "Spain"),
    )
    lines, _, _ = apply_cancellations(data)
    customer = build_customer_table(lines).iloc[0]

    assert customer["last_purchase"] == pd.Timestamp("2011-01-01")
    assert customer["orders"] == 1
    assert customer["net_revenue"] == 10.0
    assert customer["cancelled_value"] == 18.0
    assert customer["country"] == "France"
