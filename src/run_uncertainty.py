"""Stretch 2: bootstrap ranges for policy profit and a break-even heatmap.

    python -m src.run_uncertainty      (run src.run_part_c first)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from src.targeting import compare
from src.uncertainty import bootstrap_profit, intervals, profit_grid

ROOT = Path(__file__).resolve().parents[1]
SAVE_RATES = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
MARGINS = [0.10, 0.20, 0.30, 0.40, 0.50]


def main():
    predictions = pd.read_csv(ROOT / "artifacts" / "test_predictions.csv")
    windows = list(predictions.groupby("cutoff"))
    tables, grids = [], []
    for cutoff, window in windows:
        actual = compare(window).set_index("policy")["net_profit"]
        table = intervals(bootstrap_profit(window), actual)
        table.insert(0, "test_cutoff", cutoff)
        tables.append(table)
        grids.append((cutoff, profit_grid(window, SAVE_RATES, MARGINS)))

    result = pd.concat(tables)
    result.to_csv(ROOT / "reports" / "profit_intervals.csv", index=False, float_format="%.0f")
    print(result.to_string(index=False, float_format="{:,.0f}".format))

    pd.concat([grid.rename(index="{:.0%}".format).assign(test_cutoff=cutoff) for cutoff, grid in grids]).to_csv(
        ROOT / "reports" / "break_even.csv", index_label="margin", float_format="%.0f")

    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    for axis, (cutoff, grid) in zip(axes.flat, grids):
        values = grid.to_numpy()
        limit = np.abs(values).max() or 1
        axis.imshow(values, cmap="RdBu", norm=TwoSlopeNorm(0, -limit, limit), origin="lower", aspect="auto")
        for (row, column), value in np.ndenumerate(values):
            axis.text(column, row, f"{value / 1000:.1f}k", ha="center", va="center", fontsize=8,
                      color="white" if abs(value) > 0.6 * limit else "black")
        axis.set_xticks(range(len(SAVE_RATES)), [f"{s:.0%}" for s in SAVE_RATES])
        axis.set_yticks(range(len(MARGINS)), [f"{m:.0%}" for m in MARGINS])
        axis.set_xlabel("Save rate")
        axis.set_ylabel("Gross margin")
        axis.set_title(f"Policy C net profit, test window {cutoff} (list chosen at 25% / 30%)")
    figure.tight_layout()
    figure.savefig(ROOT / "reports" / "break_even.png", dpi=130)


if __name__ == "__main__":
    main()
