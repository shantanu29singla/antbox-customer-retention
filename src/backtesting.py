"""Time-ordered windows: features from the past, labels from the next 90 days."""
import pandas as pd

from src.customer_features import features_at, purchases_before

CUTOFFS = [pd.Timestamp(d) for d in
           ("2010-09-10", "2010-12-10", "2011-03-11", "2011-06-10", "2011-09-10")]
HORIZON = pd.Timedelta(days=90)


def churn_labels(lines, matches, cutoff, customers):
    """1 if the customer keeps no purchase in the 90 days from the cutoff.

    Only cancellations made before the window ends are used, so a training
    label never depends on anything after its own window.
    """
    end = cutoff + HORIZON
    by_end = purchases_before(lines, matches, end, "known_then")
    buyers = by_end.loc[by_end["InvoiceDate"] >= cutoff, "Customer ID"].astype(int)
    return pd.Series((~customers.isin(buyers)).astype(int), index=customers, name="churned")


def snapshot(clean, lines, matches, cutoff, method):
    table = features_at(clean, lines, matches, cutoff, method)
    table["churned"] = churn_labels(lines, matches, cutoff, table.index)
    table["cutoff"] = cutoff
    return table


def build_snapshots(clean, lines, matches, method, cutoffs=CUTOFFS):
    return pd.concat([snapshot(clean, lines, matches, c, method) for c in cutoffs])


def time_splits(snapshots, cutoffs=CUTOFFS):
    """Yield (test cutoff, train rows, test rows). Training is always in the past."""
    # The first cutoff is never tested: nothing older exists to train on.
    for test_cutoff in cutoffs[1:]:
        # A window can be used for training only once its 90 days are over.
        earlier = [c for c in cutoffs if c + HORIZON <= test_cutoff]
        train = snapshots[snapshots["cutoff"].isin(earlier)]
        test = snapshots[snapshots["cutoff"] == test_cutoff]
        yield test_cutoff, train, test
