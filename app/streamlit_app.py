"""Retention targeting: one screen over pre-computed test predictions.

    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.targeting import BUDGET, COST, MARGIN, SAVE_RATE, compare, expected_value, select  # noqa: E402

C = "C. Expected value"
SHORT = {"A. Recency": "A. Recency", "B. Churn only": "B. Churn only", C: "C. Expected value",
         "Extra: recency, recent spenders only": "Extra: recent spenders"}


@st.cache_data
def load_predictions():
    return pd.read_csv(ROOT / "artifacts" / "test_predictions.csv")


@st.cache_data
def profit_by_budget(test_date, cost, margin, save_rate):
    """Net profit of each policy at a range of budgets."""
    window = load_predictions()
    window = window[window["cutoff"] == test_date]
    tables = []
    for budget in range(500, 20001, 500):
        table = compare(window, budget, cost, margin, save_rate)
        tables.append(table.assign(budget=budget, policy=table["policy"].map(SHORT)))
    return pd.concat(tables)


st.set_page_config(page_title="Customer retention targeting", layout="wide")
st.title("Who should get the retention offer?")
st.caption("A backtest: pick customers on the test date, then check what really happened in the next "
           "90 days. A customer has churned if they bought nothing in that time. Money is in GBP.")

predictions = load_predictions()
dates = sorted(predictions["cutoff"].unique())

with st.sidebar:
    st.header("Assumptions")
    test_date = st.selectbox("Test date", dates, index=len(dates) - 1)
    budget = st.slider("Budget", 500, 20000, int(BUDGET), step=500)
    cost = st.slider("Offer cost per customer", 1, 50, int(COST))
    margin = st.slider("Gross margin (%)", 5, 80, int(MARGIN * 100)) / 100
    save_rate = st.slider("Save rate (%)", 1, 60, int(SAVE_RATE * 100),
                          help="Share of leaving customers the offer keeps. Assumed, not measured.") / 100

window = predictions[predictions["cutoff"] == test_date]
settings = dict(budget=budget, cost=cost, margin=margin, save_rate=save_rate)
results = compare(window, **settings)
by_policy = results.set_index("policy")
chosen = select(window, C, **settings)
ev = by_policy.loc[C]

# Headline numbers for Policy C
first, second, third, fourth = st.columns(4)
first.metric("Net profit, expected value", f"{ev['net_profit']:,.0f}")
second.metric("Return on spend", f"{ev['roi_pct']:.0f}%")
third.metric("Customers to target", f"{int(ev['targeted']):,}")
fourth.metric("Ahead of recency by",
              f"{ev['net_profit'] - by_policy.loc['A. Recency', 'net_profit']:,.0f}")

best = by_policy.loc[["A. Recency", "B. Churn only", C], "net_profit"].idxmax()
if len(chosen) == 0:
    st.warning("No customer is worth the offer at these settings. Do not run the campaign.")
elif ev["net_profit"] <= 0:
    st.error(f"Expected value targeting would have lost {-ev['net_profit']:,.0f} at these settings.")
elif best == C:
    st.success(f"Use expected value targeting: contact {len(chosen):,} customers, spend "
               f"{ev['cost']:,.0f} and earn {ev['net_profit']:,.0f} net in this test window.")
else:
    st.info(f"{best} did better than expected value targeting at these settings.")

st.subheader("Policies compared")
shown = results.assign(policy=results["policy"].map(SHORT))
st.dataframe(
    shown.rename(columns={"policy": "Policy", "targeted": "Targeted",
                          "actually_left": "Actually left", "cost": "Cost",
                          "net_profit": "Net profit", "roi_pct": "ROI %"}),
    hide_index=True,
    column_config={name: st.column_config.NumberColumn(format="%.0f")
                   for name in ["Cost", "Net profit", "ROI %"]},
)

left, right = st.columns(2)
with left:
    st.markdown("**Net profit by policy**")
    bars = alt.Chart(shown).mark_bar().encode(
        x=alt.X("net_profit:Q", title="Net profit"),
        y=alt.Y("policy:N", title=None, sort=None, axis=alt.Axis(labelLimit=220)),
        color=alt.condition("datum.net_profit > 0", alt.value("#2e9e5b"), alt.value("#d9534f")),
        tooltip=["policy", alt.Tooltip("net_profit:Q", format=",.0f")])
    st.altair_chart(bars, width="stretch")
with right:
    st.markdown("**Net profit as the budget grows**")
    curve = profit_by_budget(test_date, cost, margin, save_rate)
    lines = alt.Chart(curve).mark_line().encode(
        x=alt.X("budget:Q", title="Budget"),
        y=alt.Y("net_profit:Q", title="Net profit"),
        color=alt.Color("policy:N", title=None, legend=alt.Legend(orient="bottom", columns=2),
                        scale=alt.Scale(domain=list(SHORT.values()),
                                        range=["#8a8f98", "#4f9dde", "#2e9e5b", "#e0952f"])),
        # B is dashed so that A stays visible underneath when the two coincide.
        strokeDash=alt.StrokeDash("policy:N", legend=None,
                                  scale=alt.Scale(domain=list(SHORT.values()),
                                                  range=[[1, 0], [6, 6], [1, 0], [1, 0]])),
        tooltip=["policy", "budget", alt.Tooltip("net_profit:Q", format=",.0f")])
    marker = alt.Chart(pd.DataFrame({"budget": [budget]})).mark_rule(strokeDash=[4, 4],
                                                                    color="gray").encode(x="budget:Q")
    st.altair_chart(lines + marker, width="stretch")

st.caption("Net profit assumes each targeted customer who really left is saved at the save rate, "
           "and is worth margin x their last-90-day spend.")

st.subheader("Target list")
# Only what is known on the test date: no outcomes in the exported list.
target_list = chosen[["customer_id", "p_churn", "spend_90", "ev"]].rename(
    columns={"customer_id": "Customer ID", "p_churn": "Churn chance",
             "spend_90": "Spend, last 90 days", "ev": "Expected value"})
st.dataframe(target_list, hide_index=True, height=240,
             column_config={"Churn chance": st.column_config.NumberColumn(format="%.2f"),
                            "Spend, last 90 days": st.column_config.NumberColumn(format="%.2f"),
                            "Expected value": st.column_config.NumberColumn(format="%.2f")})
st.download_button("Download target list (CSV)", target_list.to_csv(index=False, float_format="%.4f"),
                   file_name=f"target_list_{test_date}.csv", mime="text/csv")

st.subheader("Look up a customer")
customer_id = st.selectbox("Customer ID", window["customer_id"].sort_values(), index=None, key="customer",
                           placeholder="Type or pick a customer ID")
if customer_id is not None:
    customer = window[window["customer_id"] == customer_id]
    value = expected_value(customer, cost, margin, save_rate).iloc[0]
    targeted = customer_id in set(chosen["customer_id"])
    chance, spend = customer["p_churn"].iloc[0], customer["spend_90"].iloc[0]

    first, second, third = st.columns(3)
    first.metric("Churn chance", f"{chance:.0%}")
    second.metric("Expected value", f"{value:,.2f}")
    third.metric("Decision", "Target" if targeted else "Skip")

    st.code(f"{chance:.2f} chance x {save_rate:.0%} saved x {margin:.0%} margin x {spend:,.2f} spend"
            f" - {cost} cost = {value:,.2f}", language=None)
    if targeted:
        st.write("Expected value is above zero and ranks within the budget.")
    elif value > 0:
        st.write("Expected value is above zero, but other customers rank higher and use up the budget.")
    else:
        st.write("Expected saving is smaller than the cost of the offer.")
    st.write(f"Last purchase {customer['recency_days'].iloc[0]} days before the test date.")
