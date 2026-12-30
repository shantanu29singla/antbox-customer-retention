"""Who gets the retention offer, and what each choice earns."""
import pandas as pd

COST, MARGIN, SAVE_RATE, BUDGET = 15.0, 0.30, 0.25, 5000.0

POLICIES = ["A. Recency", "B. Churn only", "C. Expected value"]
EXTRA_POLICY = "Extra: recency, recent spenders only"


def expected_value(customers, cost=COST, margin=MARGIN, save_rate=SAVE_RATE):
    """P(churn) x save rate x margin x expected spend - cost."""
    return customers["p_churn"] * save_rate * margin * customers["spend_90"] - cost


def select(customers, policy, budget=BUDGET, cost=COST, margin=MARGIN, save_rate=SAVE_RATE):
    """Return the customers a policy targets. Ties are broken by customer ID."""
    # The budget buys whole offers only: 5,000 at 15 is 333 customers.
    slots = int(budget // cost)
    pool = customers.assign(ev=expected_value(customers, cost, margin, save_rate))
    if policy == "A. Recency":
        order = "recency_days"
    elif policy == EXTRA_POLICY:
        pool, order = pool[pool["spend_90"] > 0], "recency_days"
    elif policy == "B. Churn only":
        order = "p_churn"
    elif policy == "C. Expected value":
        pool, order = pool[pool["ev"] > 0], "ev"
    else:
        raise ValueError(f"Unknown policy: {policy}")
    # The customer ID tie-break makes the list the same on every run.
    return pool.sort_values([order, "customer_id"], ascending=[False, True]).head(slots)


def compare(customers, budget=BUDGET, cost=COST, margin=MARGIN, save_rate=SAVE_RATE):
    """Net profit per policy, using who actually left in the test window.

    A targeted customer who left is assumed to be saved with probability save_rate.
    One who would have stayed anyway only costs money.
    """
    rows = []
    for policy in POLICIES + [EXTRA_POLICY]:
        chosen = select(customers, policy, budget, cost, margin, save_rate)
        spent = cost * len(chosen)
        # Uses what really happened (churned), not the model's prediction.
        gained = (chosen["churned"] * save_rate * margin * chosen["spend_90"]).sum()
        rows.append({"policy": policy, "targeted": len(chosen),
                     "actually_left": int(chosen["churned"].sum()), "cost": spent,
                     "net_profit": gained - spent,
                     "roi_pct": 100 * (gained - spent) / spent if spent else 0.0})
    return pd.DataFrame(rows)
