import pandas as pd

from src.cancellation_matching import match_cancellations


def ledger(*rows):
    """Each row is (invoice, quantity, date). Same customer, product and price."""
    frame = pd.DataFrame(rows, columns=["Invoice", "Quantity", "InvoiceDate"])
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"])
    return frame.assign(**{"Customer ID": 1, "StockCode": "22087", "Price": 2.5})


def test_partial_cancellation():
    matches, unmatched = match_cancellations(ledger(("1", 10, "2011-01-01"), ("C2", -4, "2011-01-02")))
    assert matches["matched_quantity"].tolist() == [4]
    assert unmatched.empty


def test_latest_purchase_is_used_first():
    matches, _ = match_cancellations(ledger(
        ("1", 10, "2011-01-01"), ("2", 5, "2011-01-05"), ("C3", -8, "2011-01-10")))
    assert list(zip(matches["purchase_invoice"], matches["matched_quantity"])) == [("2", 5), ("1", 3)]


def test_extra_quantity_is_reported_and_totals_are_kept():
    matches, unmatched = match_cancellations(ledger(("1", 3, "2011-01-01"), ("C2", -5, "2011-01-02")))
    assert matches["matched_quantity"].sum() == 3
    assert unmatched["unmatched_quantity"].sum() == 2


def test_later_purchase_is_never_matched():
    matches, unmatched = match_cancellations(ledger(("C1", -5, "2011-01-01"), ("2", 5, "2011-01-02")))
    assert matches.empty
    assert unmatched["unmatched_quantity"].sum() == 5


def test_same_minute_purchase_and_cancellation():
    matches, _ = match_cancellations(ledger(("C2", -5, "2011-01-01"), ("1", 5, "2011-01-01")))
    assert matches["matched_quantity"].sum() == 5


def test_repeated_index_labels():
    data = ledger(("1", 5, "2011-01-01"), ("C2", -5, "2011-01-02"))
    data.index = [7, 7]
    matches, _ = match_cancellations(data)
    assert (matches["purchase_row"].iloc[0], matches["cancellation_row"].iloc[0]) == (0, 1)


def test_missing_customer_is_not_matched():
    data = ledger(("1", 5, "2011-01-01"), ("C2", -5, "2011-01-02"))
    data["Customer ID"] = None
    matches, unmatched = match_cancellations(data)
    assert matches.empty
    assert unmatched["unmatched_quantity"].sum() == 5
