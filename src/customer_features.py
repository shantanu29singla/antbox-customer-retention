"""Steps 3 and 4: apply cancellations, then build one row per customer."""
import pandas as pd

from src.cancellation_matching import match_cancellations

WHOLESALE_QUANTILE = 0.99


def apply_cancellations(clean):
    """Return (purchase lines with what is left of them, matches, unmatched)."""
    # Unmatched cancellations have no purchase to subtract from, so revenue
    # here is 'retained purchase revenue'. The unmatched total is reported.
    matches, unmatched = match_cancellations(clean)
    cancelled = matches.groupby("purchase_row")["matched_quantity"].sum()

    lines = clean[clean["Quantity"] > 0].copy()
    cancelled = cancelled.reindex(lines.index, fill_value=0).astype(int)
    lines["retained_quantity"] = lines["Quantity"] - cancelled
    lines["gross_value"] = lines["Quantity"] * lines["Price"]
    lines["retained_value"] = lines["retained_quantity"] * lines["Price"]
    return lines, matches, unmatched


def main_country(lines):
    """Country with the most orders for each customer. Ties go alphabetically."""
    orders = (lines.groupby(["Customer ID", "Country"])["Invoice"].nunique()
              .reset_index(name="orders")
              .sort_values(["Customer ID", "orders", "Country"], ascending=[True, False, True]))
    return orders.drop_duplicates("Customer ID").set_index("Customer ID")["Country"]


def build_customer_table(lines):
    """One row per customer with at least one purchase that was not fully cancelled."""
    kept = lines[lines["retained_quantity"] > 0]
    table = kept.groupby("Customer ID").agg(
        first_purchase=("InvoiceDate", "min"),
        last_purchase=("InvoiceDate", "max"),
        orders=("Invoice", "nunique"),
        units=("retained_quantity", "sum"),
        net_revenue=("retained_value", "sum"),
        country_count=("Country", "nunique"),
    )
    gross = lines.groupby("Customer ID")["gross_value"].sum()
    table["gross_revenue"] = gross.reindex(table.index)
    table["cancelled_value"] = table["gross_revenue"] - table["net_revenue"]
    table["country"] = main_country(kept).reindex(table.index)
    table["multi_country"] = table["country_count"] > 1

    # Flag the biggest buyers, but keep them in the data.
    threshold = table["net_revenue"].quantile(WHOLESALE_QUANTILE)
    table["wholesale"] = table["net_revenue"] > threshold

    table.index = table.index.astype(int)
    return table.rename_axis("customer_id").reset_index()


# ---------------------------------------------------------------------------
# Part B: what we can say about each customer on a cutoff date
# ---------------------------------------------------------------------------

ACTIVE_DAYS = 365
FEATURES = ["recency_days", "tenure_days", "orders_90", "orders_180", "orders_365",
            "spend_90", "spend_180", "cancelled_180", "is_uk"]


def dated_matches(clean, matches):
    """Add to every match the date on which its cancellation happened."""
    dates = clean["InvoiceDate"].reindex(matches["cancellation_row"]).to_numpy()
    return matches.assign(cancelled_on=dates)


def purchases_before(lines, matches, cutoff, method):
    """Purchase lines dated before the cutoff, after cancellations.

    method="brief"       also removes orders cancelled after the cutoff
                         (the assignment's late-cancellation rule).
    method="known_then"  removes only cancellations made before the cutoff.
    """
    if method not in ("brief", "known_then"):
        raise ValueError(f"Unknown method: {method}")

    # Strictly before the cutoff: a purchase on the cutoff day belongs to the future.
    past = lines[lines["InvoiceDate"] < cutoff].copy()
    # 'lines' already has every cancellation subtracted (the 'brief' rule).
    # For 'known_then', redo it using only cancellations that had happened.
    if method == "known_then":
        known = matches[matches["cancelled_on"] < cutoff]
        cancelled = known.groupby("purchase_row")["matched_quantity"].sum()
        cancelled = cancelled.reindex(past.index, fill_value=0).astype(int)
        past["retained_quantity"] = past["Quantity"] - cancelled
        past["retained_value"] = past["retained_quantity"] * past["Price"]
    return past[past["retained_quantity"] > 0]


def features_at(clean, lines, matches, cutoff, method):
    """One row per active customer, described as of the cutoff."""
    past = purchases_before(lines, matches, cutoff, method)

    def window(days):
        return past[past["InvoiceDate"] >= cutoff - pd.Timedelta(days=days)]

    customers = past.groupby("Customer ID")
    table = pd.DataFrame({
        "recency_days": (cutoff - customers["InvoiceDate"].max()).dt.days,
        # Capped so that early and late cutoffs are comparable.
        "tenure_days": (cutoff - customers["InvoiceDate"].min()).dt.days.clip(upper=270),
    })
    for days in (90, 180, 365):
        recent = window(days).groupby("Customer ID")
        table[f"orders_{days}"] = recent["Invoice"].nunique()
        if days < 365:
            table[f"spend_{days}"] = recent["retained_value"].sum()

    # How much the customer sent back recently, using only past dates.
    returns = clean[(clean["Quantity"] < 0) & (clean["InvoiceDate"] < cutoff)
                    & (clean["InvoiceDate"] >= cutoff - pd.Timedelta(days=180))]
    table["cancelled_180"] = (-returns["Quantity"] * returns["Price"]).groupby(returns["Customer ID"]).sum()
    last_country = past.sort_values("InvoiceDate", kind="stable").groupby("Customer ID")["Country"].last()
    table["is_uk"] = (last_country == "United Kingdom").astype(int)

    # No purchase or return in a period means zero, not unknown.
    table = table.fillna(0)
    table = table[table["recency_days"] < ACTIVE_DAYS]
    table.index = table.index.astype(int)
    return table.rename_axis("customer_id")[FEATURES].sort_index()
