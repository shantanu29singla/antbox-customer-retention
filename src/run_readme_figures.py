"""Print the README figures that no other script reports.

    python -m src.run_readme_figures      (run src.run_part_c first)
"""
from pathlib import Path

import pandas as pd

from src.cleaning import clean_transactions
from src.customer_features import apply_cancellations
from src.data_loading import load_transactions
from src.targeting import COST, MARGIN, SAVE_RATE, expected_value, select

ROOT = Path(__file__).resolve().parents[1]


def share_of_gaps_within(lines, days=365):
    """Share of gaps between a customer's purchase days that are at most this long."""
    kept = lines[lines["retained_quantity"] > 0]
    visits = (kept.assign(day=kept["InvoiceDate"].dt.normalize())[["Customer ID", "day"]]
              .drop_duplicates().sort_values(["Customer ID", "day"]))
    gaps = visits.groupby("Customer ID")["day"].diff().dt.days.dropna()
    return (gaps <= days).mean()


def latest_window_figures(predictions):
    """Expected profit of C's list, and the save rate at which it breaks even."""
    window = predictions[predictions["cutoff"] == predictions["cutoff"].max()]
    chosen = select(window, "C. Expected value")
    saved_value = (MARGIN * chosen["churned"] * chosen["spend_90"]).sum()
    return expected_value(chosen).sum(), COST * len(chosen) / saved_value


def main():
    data, overlap = load_transactions()
    lines, _, _ = apply_cancellations(clean_transactions(data, overlap)[0])
    expected, break_even = latest_window_figures(pd.read_csv(ROOT / "artifacts" / "test_predictions.csv"))
    table = pd.DataFrame(
        [("Purchase gaps of 365 days or less %", 100 * share_of_gaps_within(lines)),
         ("Latest window: profit the model expected from C's list", expected),
         (f"Latest window: break-even save rate % (list chosen at {SAVE_RATE:.0%})", 100 * break_even)],
        columns=["figure", "value"])
    table.to_csv(ROOT / "reports" / "readme_figures.csv", index=False, float_format="%.1f")
    print(table.to_string(index=False, float_format="{:,.1f}".format))


if __name__ == "__main__":
    main()
