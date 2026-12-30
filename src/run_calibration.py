"""Stretch 1: calibration error and Policy C profit, before and after calibration.

    python -m src.run_calibration      (run src.run_part_b first)
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import brier_score_loss

from src.backtesting import time_splits
from src.calibration import calibrate_split, expected_calibration_error
from src.churn_model import fit_logistic, prepare
from src.evaluation import reliability_chart
from src.targeting import compare

ROOT = Path(__file__).resolve().parents[1]


def main():
    snapshots = pd.read_csv(ROOT / "artifacts" / "snapshots_brief.csv", parse_dates=["cutoff"])
    rows, last = [], None
    for cutoff, train, test in time_splits(snapshots):
        versions = calibrate_split(train, test)
        if versions is None:
            continue
        main_model = fit_logistic(train).predict_proba(prepare(test))[:, 1]
        for name, probability in {"current model": main_model, **versions}.items():
            profit = compare(test.assign(p_churn=probability)).set_index("policy")
            rows.append({"test_cutoff": cutoff.date(), "version": name,
                         "churn_rate": test["churned"].mean(),
                         "mean_predicted": probability.mean(),
                         "ece": expected_calibration_error(test["churned"], probability),
                         "brier": brier_score_loss(test["churned"], probability),
                         "c_targeted": profit.loc["C. Expected value", "targeted"],
                         "c_net_profit": profit.loc["C. Expected value", "net_profit"]})
        last = (cutoff, test, versions)

    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "reports" / "calibration.csv", index=False, float_format="%.4f")
    cutoff, test, versions = last
    reliability_chart(test["churned"], versions, ROOT / "reports" / "calibration.png",
                      f"Calibration, test window {cutoff.date()}")
    print(table.to_string(index=False, float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
