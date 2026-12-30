"""Stretch 3: slice audit on every test window.

    python -m src.run_slices      (run src.run_part_c first)
"""
from pathlib import Path

import pandas as pd

from src.slices import slice_table

ROOT = Path(__file__).resolve().parents[1]


def main():
    predictions = pd.read_csv(ROOT / "artifacts" / "test_predictions.csv")
    tables = []
    for cutoff, window in predictions.groupby("cutoff"):
        table = slice_table(window)
        table.insert(0, "test_cutoff", cutoff)
        tables.append(table)
    result = pd.concat(tables)
    result.to_csv(ROOT / "reports" / "slice_audit.csv", index=False, float_format="%.4f")
    print(result.to_string(index=False, float_format="{:,.3f}".format))


if __name__ == "__main__":
    main()
