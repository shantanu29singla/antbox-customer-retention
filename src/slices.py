"""Where does the model work worse? Scores and Policy C results by customer group."""
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.targeting import COST, MARGIN, SAVE_RATE, select


def slice_masks(customers):
    """Groups based only on what was known at the test date.

    Wholesale here means the top 1% by spend in the 180 days before the test date.
    """
    # spend_180 is known at the test date; lifetime spend would leak the future.
    wholesale = customers["spend_180"] > customers["spend_180"].quantile(0.99)
    single = customers["orders_365"] == 1
    uk = customers["is_uk"] == 1
    return {"wholesale": wholesale, "retail": ~wholesale,
            "single order": single, "repeat": ~single,
            "UK": uk, "international": ~uk}


def slice_table(customers):
    chosen = set(select(customers, "C. Expected value")["customer_id"])
    rows = []
    for name, mask in slice_masks(customers).items():
        group = customers[mask]
        targeted = group[group["customer_id"].isin(chosen)]
        profit = (targeted["churned"] * SAVE_RATE * MARGIN * targeted["spend_90"] - COST).sum()
        both = group["churned"].nunique() == 2
        rows.append({"group": name, "customers": len(group),
                     "churn_rate": group["churned"].mean(),
                     "mean_predicted": group["p_churn"].mean(),
                     "pr_auc": average_precision_score(group["churned"], group["p_churn"]) if both else None,
                     "roc_auc": roc_auc_score(group["churned"], group["p_churn"]) if both else None,
                     "c_targeted": len(targeted), "c_net_profit": profit})
    return pd.DataFrame(rows)
