"""Train and compare the baseline and the model on each test window.

    python -m src.run_part_c      (run src.run_part_b first)
"""
from pathlib import Path

import pandas as pd

from src.backtesting import time_splits
from src.churn_model import feature_weights, fit_logistic, prepare, recency_baseline
from src.evaluation import reliability_chart, score

ROOT = Path(__file__).resolve().parents[1]


def evaluate(snapshots, method):
    """Return (scores per window, test predictions, last model)."""
    scores, predictions, model = [], [], None
    for cutoff, train, test in time_splits(snapshots):
        model = fit_logistic(train)
        probability = model.predict_proba(prepare(test))[:, 1]
        baseline = recency_baseline(train, test)
        for name, ranking, chance in [("recency rule", test["recency_days"], baseline),
                                      ("logistic regression", probability, probability)]:
            scores.append({"method": method, "test_cutoff": cutoff.date(), "model": name,
                           "customers": len(test), "churn_rate": test["churned"].mean(),
                           **score(test["churned"], ranking, chance)})
        predictions.append(test.assign(p_baseline=baseline, p_churn=probability))
    return scores, pd.concat(predictions), model


def main():
    all_scores = []
    for method in ("brief", "known_then"):
        path = ROOT / "artifacts" / f"snapshots_{method}.csv"
        snapshots = pd.read_csv(path, parse_dates=["cutoff"])
        scores, predictions, model = evaluate(snapshots, method)
        all_scores += scores
        if method == "brief":
            predictions.to_csv(ROOT / "artifacts" / "test_predictions.csv",
                               index=False, float_format="%.6f")
            feature_weights(model).to_csv(ROOT / "reports" / "feature_weights.csv",
                                          index=False, float_format="%.3f")
            last = predictions[predictions["cutoff"] == predictions["cutoff"].max()]
            reliability_chart(last["churned"],
                              {"logistic regression": last["p_churn"], "recency rule": last["p_baseline"]},
                              ROOT / "reports" / "reliability.png",
                              f"Final test window, {last['cutoff'].iloc[0].date()}")

    table = pd.DataFrame(all_scores)
    table.to_csv(ROOT / "reports" / "model_scores.csv", index=False, float_format="%.4f")
    print(table.to_string(index=False, float_format="{:.3f}".format))
    print("\nFeature weights (final model)")
    print(pd.read_csv(ROOT / "reports" / "feature_weights.csv").to_string(index=False))


if __name__ == "__main__":
    main()
