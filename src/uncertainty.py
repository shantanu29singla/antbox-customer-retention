"""How sure are we about the profit, and when does Policy C stop making money?"""
import numpy as np
import pandas as pd

from src.targeting import BUDGET, COST, POLICIES, compare, select

C = "C. Expected value"


def bootstrap_profit(customers, samples=1000, seed=42):
    """Net profit of each policy on resampled copies of the test customers.

    The model is not refitted, and the save rate is held fixed.
    """
    # A fixed seed gives the same ranges on every run.
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(samples):
        picked = customers.iloc[rng.integers(0, len(customers), len(customers))]
        rows.append(compare(picked).set_index("policy")["net_profit"])
    return pd.DataFrame(rows).reset_index(drop=True)


def intervals(profits, actual):
    """95% range per policy, plus how far C is ahead of the better of A and B."""
    columns = {name: profits[name] for name in profits.columns}
    columns["C minus better of A and B"] = profits[C] - profits[POLICIES[:2]].max(axis=1)
    actual = dict(actual)
    actual["C minus better of A and B"] = actual[C] - max(actual[p] for p in POLICIES[:2])
    return pd.DataFrame([{"policy": name, "net_profit": actual[name],
                          "low_95": np.percentile(values, 2.5),
                          "high_95": np.percentile(values, 97.5)}
                         for name, values in columns.items()])


def profit_grid(customers, save_rates, margins, budget=BUDGET, cost=COST):
    """Policy C net profit if the true margin (rows) and save rate (columns) differ.

    The target list is chosen once, with the default assumptions, as it would be in
    real life: nobody knows the true save rate before the campaign.
    """
    # Choose first, then vary the truth: this shows the cost of a wrong assumption.
    chosen = select(customers, C, budget, cost)
    saved = (chosen["churned"] * chosen["spend_90"]).sum()
    return pd.DataFrame([[s * m * saved - cost * len(chosen) for s in save_rates] for m in margins],
                        index=margins, columns=save_rates)
