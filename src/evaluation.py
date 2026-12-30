"""Scores and the reliability chart."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def score(actual, ranking, probability):
    """ranking orders customers by risk; probability is used for the Brier score."""
    # PR-AUC and ROC-AUC judge the ordering; Brier judges the percentages.
    return {"pr_auc": average_precision_score(actual, ranking),
            "roc_auc": roc_auc_score(actual, ranking),
            "brier": brier_score_loss(actual, probability)}


def reliability_chart(actual, predictions, path, title):
    """predictions is a dict of name -> predicted churn probability."""
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot([0, 1], [0, 1], "k--", label="perfect")
    for name, probability in predictions.items():
        observed, predicted = calibration_curve(actual, probability, n_bins=10, strategy="quantile")
        axis.plot(predicted, observed, marker="o", label=name)
    axis.set(xlabel="Predicted chance of leaving", ylabel="Share who actually left", title=title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
