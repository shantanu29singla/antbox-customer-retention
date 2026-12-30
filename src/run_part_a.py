"""Run Part A from the raw Excel file to the customer table and reports.

    python -m src.run_part_a
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.cleaning import clean_transactions, non_product_reason
from src.customer_features import apply_cancellations, build_customer_table
from src.data_loading import load_transactions

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"


def reconcile(clean, lines, matches, unmatched, table):
    """Two separate routes to each total. Stop if they disagree."""
    value = clean["Quantity"] * clean["Price"]
    purchases = value[clean["Quantity"] > 0].sum()
    cancellations = -value[clean["Quantity"] < 0].sum()
    matched = (matches["matched_quantity"] * clean["Price"].reindex(matches["purchase_row"]).to_numpy()).sum()
    not_matched = (unmatched["unmatched_quantity"] * unmatched["price"]).sum()
    retained = lines["retained_value"].sum()

    # The first two checks are accounting identities: they catch rows that get
    # lost in matching, but do not prove each match is the right one.
    checks = [
        ("Cancellations = matched + unmatched", cancellations, matched + not_matched),
        ("Purchases - matched = retained", purchases - matched, retained),
        ("Customer table total = retained", table["net_revenue"].sum(), retained),
    ]
    report = pd.DataFrame(checks, columns=["check", "left", "right"])
    report["difference"] = report["left"] - report["right"]
    # Matching rounds prices to pennies, so allow a difference below one pound.
    if not np.isclose(report["difference"], 0, atol=1.0).all():
        raise ValueError(f"Totals do not reconcile:\n{report}")

    totals = pd.DataFrame(
        [("Purchases", purchases), ("Cancellations", cancellations),
         ("Cancellations matched to a purchase", matched),
         ("Cancellations with no matching purchase (not deducted)", not_matched),
         ("Retained revenue", retained)],
        columns=["measure", "value"])
    return report, totals


def non_product_summary(data):
    reason = non_product_reason(data["StockCode"])
    other = data[reason.notna()].assign(
        category=reason.dropna(), value=lambda d: d["Quantity"] * d["Price"],
        StockCode=lambda d: d["StockCode"].str.strip().str.upper())
    return (other.groupby(["category", "StockCode"])
            .agg(rows=("value", "size"), revenue=("value", "sum")).reset_index())


def missing_id_profile(data):
    """Evidence for excluding rows without a Customer ID."""
    missing = data["Customer ID"].isna()
    ids_per_invoice = data.assign(missing=missing).groupby("Invoice")["missing"].mean()
    rows = data[missing]
    value = rows["Quantity"] * rows["Price"]
    sales = data["Quantity"] * data["Price"]
    return pd.DataFrame(
        [("Rows without an ID", len(rows)),
         ("Invoices they belong to", rows["Invoice"].nunique()),
         ("Invoices where the ID could be copied from another line",
          int(ids_per_invoice.between(0, 1, inclusive="neither").sum())),
         ("Share of positive sales value %",
          round(100 * value[value > 0].sum() / sales[sales > 0].sum(), 1)),
         ("Of these rows: zero or negative price", int((rows["Price"] <= 0).sum())),
         ("Of these rows: negative quantity", int((rows["Quantity"] < 0).sum()))],
        columns=["measure", "value"])


def seasonality(lines):
    """Share of revenue earned in Q4.

    2010 is complete, so its full Q4 is reported. The data stops on 9 December 2011,
    so 2010 and 2011 are also compared over the same dates. Nothing is estimated.
    """
    date = lines["InvoiceDate"]
    periods = [("2010, full year", "2010-01-01", "2010-10-01", "2011-01-01"),
               ("2010, to 9 Dec", "2010-01-01", "2010-10-01", "2010-12-10"),
               ("2011, to 9 Dec", "2011-01-01", "2011-10-01", "2011-12-10")]
    rows = []
    for name, start, q4_start, end in periods:
        start, q4_start, end = map(pd.Timestamp, (start, q4_start, end))
        total = lines.loc[(date >= start) & (date < end), "retained_value"].sum()
        q4 = lines.loc[(date >= q4_start) & (date < end), "retained_value"].sum()
        rows.append((name, round(q4), round(total), round(100 * q4 / total, 1),
                     round(100 * (end - q4_start).days / (end - start).days, 1)))
    return pd.DataFrame(rows, columns=["period", "q4_revenue", "period_revenue",
                                       "q4_share_pct", "share_if_sales_were_even_pct"])


def markdown_table(frame):
    def show(x):
        if isinstance(x, str):
            return x
        return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.2f}"

    head = ["| " + " | ".join(frame.columns) + " |", "|" + " --- |" * len(frame.columns)]
    body = ["| " + " | ".join(show(x) for x in row) + " |"
            for row in frame.astype(object).itertuples(index=False)]
    return "\n".join(head + body)


def write_quality_report(outputs):
    """One readable report that brings the Part A tables together."""
    sections = [
        ("Rows and revenue removed, by reason", "waterfall"),
        ("Revenue after cancellations", "revenue_totals"),
        ("Reconciliation checks", "reconciliation_checks"),
        ("Missing Customer ID", "missing_id_profile"),
        ("Customers, wholesale buyers and countries", "part_a_summary"),
        ("Seasonality", "seasonality"),
    ]
    parts = ["# Data quality report"]
    parts += [f"## {title}\n\n{markdown_table(outputs[name].round(2))}" for title, name in sections]
    (REPORTS / "data_quality_report.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def main():
    print("Reading the Excel file (this takes a few minutes)...")
    data, overlap = load_transactions()
    clean, waterfall = clean_transactions(data, overlap)

    print("Matching cancellations...")
    lines, matches, unmatched = apply_cancellations(clean)
    table = build_customer_table(lines)
    checks, totals = reconcile(clean, lines, matches, unmatched, table)

    monthly = (lines.groupby(lines["InvoiceDate"].dt.strftime("%Y-%m"))["retained_value"]
               .sum().rename_axis("month").reset_index(name="revenue"))
    summary = pd.DataFrame(
        [("Customers", len(table)),
         ("Customers whose every purchase was cancelled (left out)",
          lines["Customer ID"].nunique() - len(table)),
         ("Wholesale customers (top 1%)", int(table["wholesale"].sum())),
         ("Wholesale share of revenue %",
          round(100 * table.loc[table["wholesale"], "net_revenue"].sum() / table["net_revenue"].sum(), 1)),
         ("Customers in more than one country", int(table["multi_country"].sum()))],
        columns=["measure", "value"])

    REPORTS.mkdir(exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)
    outputs = {"waterfall": waterfall, "revenue_totals": totals, "reconciliation_checks": checks,
               "non_product_codes": non_product_summary(data), "monthly_revenue": monthly,
               "part_a_summary": summary,
               "missing_id_profile": missing_id_profile(data),
               "seasonality": seasonality(lines)}
    for name, frame in outputs.items():
        frame.to_csv(REPORTS / f"{name}.csv", index=False, float_format="%.2f")
    write_quality_report(outputs)
    table.to_csv(ARTIFACTS / "customer_table.csv", index=False, float_format="%.2f")

    for title in ("waterfall", "revenue_totals", "reconciliation_checks",
                  "part_a_summary", "missing_id_profile", "seasonality"):
        print(f"\n{title.upper()}\n{outputs[title].to_string(index=False, float_format='{:,.2f}'.format)}")


if __name__ == "__main__":
    main()
