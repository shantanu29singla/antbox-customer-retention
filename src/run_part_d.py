"""Compare the targeting policies on every test window.

    python -m src.run_part_d      (run src.run_part_b first)
"""
from pathlib import Path

import pandas as pd

from src.run_part_c import evaluate
from src.targeting import compare

ROOT = Path(__file__).resolve().parents[1]


def main():
    results = []
    for method in ("brief", "known_then"):
        path = ROOT / "artifacts" / f"snapshots_{method}.csv"
        snapshots = pd.read_csv(path, parse_dates=["cutoff"])
        _, predictions, _ = evaluate(snapshots.reset_index(drop=True), method)
        for cutoff, window in predictions.groupby("cutoff"):
            result = compare(window)
            result.insert(0, "test_cutoff", cutoff.date())
            result.insert(0, "method", method)
            results.append(result)

    table = pd.concat(results)
    table.to_csv(ROOT / "reports" / "policy_results.csv", index=False, float_format="%.2f")
    print(table.to_string(index=False, float_format="{:,.0f}".format))


if __name__ == "__main__":
    main()
