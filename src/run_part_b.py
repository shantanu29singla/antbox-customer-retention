"""Build the backtest windows.

    python -m src.run_part_b
"""
from pathlib import Path

import pandas as pd

from src.backtesting import CUTOFFS, HORIZON, build_snapshots, time_splits
from src.cleaning import clean_transactions
from src.customer_features import apply_cancellations, dated_matches
from src.data_loading import load_transactions

ROOT = Path(__file__).resolve().parents[1]


def window_summary(snapshots, method):
    rows = []
    for cutoff, window in snapshots.groupby("cutoff"):
        repeat = window["orders_365"] > 1
        rows.append({
            "method": method,
            "cutoff": cutoff.date(),
            "window_end": (cutoff + HORIZON - pd.Timedelta(days=1)).date(),
            "active_customers": len(window),
            "churn_rate_pct": round(100 * window["churned"].mean(), 1),
            "one_order_customers": int((~repeat).sum()),
            "one_order_churn_pct": round(100 * window.loc[~repeat, "churned"].mean(), 1),
            "repeat_customers": int(repeat.sum()),
            "repeat_churn_pct": round(100 * window.loc[repeat, "churned"].mean(), 1),
        })
    return pd.DataFrame(rows)


def main():
    print("Reading and cleaning (this takes a few minutes)...")
    clean, _ = clean_transactions(*load_transactions())
    lines, matches, _ = apply_cancellations(clean)
    matches = dated_matches(clean, matches)

    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    summaries = []
    for method in ("brief", "known_then"):
        snapshots = build_snapshots(clean, lines, matches, method)
        snapshots.to_csv(ROOT / "artifacts" / f"snapshots_{method}.csv", float_format="%.2f")
        summaries.append(window_summary(snapshots, method))

    summary = pd.concat(summaries)
    summary.to_csv(ROOT / "reports" / "backtest_windows.csv", index=False)
    print(summary.to_string(index=False))

    print("\nTrain and test splits")
    for cutoff, train, test in time_splits(snapshots, CUTOFFS):
        last_end = train["cutoff"].max() + HORIZON - pd.Timedelta(days=1)
        print(f"test {cutoff.date()}: {len(test):,} customers | "
              f"train {len(train):,} rows, last training day {last_end.date()}")


if __name__ == "__main__":
    main()
