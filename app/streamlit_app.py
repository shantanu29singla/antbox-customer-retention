"""Retention targeting: one screen over pre-computed test predictions.

    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.targeting import BUDGET, COST, MARGIN, SAVE_RATE, compare, expected_value, select  # noqa: E402


@st.cache_data
def load_predictions():
    return pd.read_csv(ROOT / "artifacts" / "test_predictions.csv")


st.set_page_config(page_title="Customer retention targeting", layout="wide")
st.title("Who should get the retention offer?")
st.caption("A customer has churned if they buy nothing in the 90 days after the test date. "
           "Money is in the data's currency (GBP).")

predictions = load_predictions()
dates = sorted(predictions["cutoff"].unique())

with st.sidebar:
    test_date = st.selectbox("Test date", dates, index=len(dates) - 1)
    budget = st.slider("Budget", 500, 20000, int(BUDGET), step=500)
    cost = st.slider("Offer cost per customer", 1, 50, int(COST))
    margin = st.slider("Gross margin (%)", 5, 80, int(MARGIN * 100)) / 100
    save_rate = st.slider("Save rate (%)", 1, 60, int(SAVE_RATE * 100)) / 100

window = predictions[predictions["cutoff"] == test_date]
settings = dict(budget=budget, cost=cost, margin=margin, save_rate=save_rate)

st.subheader("Policies compared")
results = compare(window, **settings)
st.dataframe(
    results.rename(columns={"policy": "Policy", "targeted": "Targeted",
                            "actually_left": "Actually left", "cost": "Cost",
                            "net_profit": "Net profit", "roi_pct": "ROI %"}),
    hide_index=True,
    column_config={name: st.column_config.NumberColumn(format="%.0f")
                   for name in ["Cost", "Net profit", "ROI %"]},
)
st.bar_chart(results, x="policy", y="net_profit", x_label="", y_label="Net profit", horizontal=True)
st.caption("Net profit assumes each targeted customer who really left is saved at the save rate, "
           "and is worth margin x their last-90-day spend. The save rate is an assumption, not measured.")

st.subheader("Look up a customer")
customer_id = st.selectbox("Customer ID", window["customer_id"].sort_values(), index=None, key="customer",
                           placeholder="Type or pick a customer ID")
if customer_id is not None:
    customer = window[window["customer_id"] == customer_id]
    value = expected_value(customer, cost, margin, save_rate).iloc[0]
    targeted = customer_id in set(select(window, "C. Expected value", **settings)["customer_id"])

    first, second, third = st.columns(3)
    first.metric("Churn chance", f"{customer['p_churn'].iloc[0]:.0%}")
    second.metric("Expected value", f"{value:,.2f}")
    third.metric("Decision", "Target" if targeted else "Skip")

    if targeted:
        st.write("Expected value is above zero and ranks within the budget.")
    elif value > 0:
        st.write("Expected value is above zero, but other customers rank higher and use up the budget.")
    else:
        st.write("Expected saving is smaller than the cost of the offer.")
    st.write(f"Last purchase {customer['recency_days'].iloc[0]} days before the test date. "
             f"Spend in the last 90 days: {customer['spend_90'].iloc[0]:,.2f}.")
