import numpy as np
import pandas as pd
import pytest

from src.backtesting import CUTOFFS, HORIZON, churn_labels, time_splits
from src.customer_features import FEATURES, apply_cancellations, dated_matches, features_at
from src.run_part_c import evaluate

CUTOFF = pd.Timestamp("2011-03-10")

PAST = [("1", 25, "2011-01-05"), ("2", 50, "2011-03-01")]
LATE_CANCEL = ("C3", -50, "2011-03-20")
FUTURE_BUY = ("4", 500, "2011-04-01")


def prepare(rows):
    clean = pd.DataFrame(rows, columns=["Invoice", "Quantity", "InvoiceDate"])
    clean["InvoiceDate"] = pd.to_datetime(clean["InvoiceDate"])
    clean = clean.assign(**{"Customer ID": 1, "StockCode": "22087", "Price": 2.0,
                            "Country": "United Kingdom"})
    lines, matches, _ = apply_cancellations(clean)
    return clean, lines, dated_matches(clean, matches)


def features(rows, method):
    return features_at(*prepare(rows), CUTOFF, method)


@pytest.mark.parametrize("method", ["brief", "known_then"])
def test_future_purchases_change_no_feature(method):
    pd.testing.assert_frame_equal(features(PAST, method), features(PAST + [FUTURE_BUY], method))


def test_brief_method_drops_an_order_cancelled_after_the_cutoff():
    row = features(PAST + [LATE_CANCEL], "brief").iloc[0]
    assert (row["spend_90"], row["orders_90"], row["recency_days"]) == (50.0, 1, 64)


def test_known_then_method_ignores_everything_after_the_cutoff():
    pd.testing.assert_frame_equal(
        features(PAST, "known_then"),
        features(PAST + [LATE_CANCEL, FUTURE_BUY], "known_then"))


def test_purchase_on_the_cutoff_date_is_not_a_feature():
    on_the_day = ("5", 10, "2011-03-10")
    pd.testing.assert_frame_equal(features(PAST, "brief"), features(PAST + [on_the_day], "brief"))


def test_label_looks_only_inside_the_90_days():
    for date, churned in [("2011-04-01", 0), ("2011-07-01", 1)]:
        _, lines, matches = prepare(PAST + [("9", 5, date)])
        assert churn_labels(lines, matches, CUTOFF, pd.Index([1])).iloc[0] == churned


def test_windows_do_not_overlap():
    for earlier, later in zip(CUTOFFS, CUTOFFS[1:]):
        assert earlier + HORIZON <= later


def test_training_always_ends_before_the_test_date():
    snapshots = pd.DataFrame({"cutoff": CUTOFFS})
    for test_cutoff, train, test in time_splits(snapshots):
        assert len(train) > 0
        assert (train["cutoff"] + HORIZON <= test_cutoff).all()
        assert (test["cutoff"] == test_cutoff).all()


def test_a_cancellation_after_the_window_does_not_change_the_label():
    rows = PAST + [("9", 5, "2011-04-01"), ("C9", -5, "2011-07-01")]
    _, lines, matches = prepare(rows)
    assert churn_labels(lines, matches, CUTOFF, pd.Index([1])).iloc[0] == 0


def test_a_later_country_does_not_change_the_country_feature():
    def is_uk(countries):
        clean = pd.DataFrame(
            [("1", 25, "2011-01-05"), ("4", 500, "2011-04-01")],
            columns=["Invoice", "Quantity", "InvoiceDate"])
        clean["InvoiceDate"] = pd.to_datetime(clean["InvoiceDate"])
        clean = clean.assign(**{"Customer ID": 1, "StockCode": "22087", "Price": 2.0,
                                "Country": countries})
        lines, matches, _ = apply_cancellations(clean)
        table = features_at(clean, lines, dated_matches(clean, matches), CUTOFF, "brief")
        return table["is_uk"].iloc[0]

    assert is_uk(["United Kingdom", "France"]) == 1


def fake_snapshots():
    rng = np.random.default_rng(0)
    tables = []
    for cutoff in CUTOFFS:
        table = pd.DataFrame(rng.integers(1, 200, (60, len(FEATURES))), columns=FEATURES)
        table["churned"] = rng.integers(0, 2, 60)
        table["cutoff"] = cutoff
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


@pytest.mark.parametrize("cutoff", CUTOFFS[1:])
def test_predictions_ignore_outcomes_of_the_test_window_and_later(cutoff):
    original = fake_snapshots()
    changed = original.copy()
    later = changed["cutoff"] >= cutoff
    changed.loc[later, "churned"] = 1 - changed.loc[later, "churned"]

    def predictions(snapshots):
        table = evaluate(snapshots, "brief")[1]
        return table.loc[table["cutoff"] == cutoff, ["p_churn", "p_baseline"]]

    pd.testing.assert_frame_equal(predictions(original), predictions(changed))


def test_known_then_features_match_those_built_with_later_data_deleted():
    rows = PAST + [LATE_CANCEL, FUTURE_BUY, ("5", 10, "2011-03-10"), ("C6", -10, "2011-05-01")]
    past_only = [row for row in rows if pd.Timestamp(row[2]) < CUTOFF]
    pd.testing.assert_frame_equal(features(rows, "known_then"), features(past_only, "known_then"))
