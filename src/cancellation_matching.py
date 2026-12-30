import pandas as pd
from collections import defaultdict


MATCH_COLUMNS = [
    "purchase_row",
    "cancellation_row",
    "purchase_invoice",
    "cancellation_invoice",
    "customer_id",
    "stock_code",
    "matched_quantity",
    "price",
]

UNMATCHED_COLUMNS = [
    "cancellation_row",
    "cancellation_invoice",
    "customer_id",
    "stock_code",
    "unmatched_quantity",
    "price",
]


def match_cancellations(df):
    """
    Link C-prefixed negative transactions to earlier purchases.

    Rules:
    - Purchase: positive quantity, non-C invoice.
    - Cancellation candidate: negative quantity, C-prefixed invoice.
    - Same customer, stripped StockCode and price rounded to 2 decimals.
    - Only whole-number quantities and valid customer/product/date/price
      records are eligible for matching.
    - A cancellation cannot match a later purchase.
    - LIFO: latest available purchase is consumed first.
    - At identical timestamps, purchases are processed before cancellations.

    Returned row references are zero-based row positions in the input
    DataFrame, not its index labels.
    """

    required_columns = [
        "Invoice",
        "StockCode",
        "Quantity",
        "Price",
        "Customer ID",
        "InvoiceDate",
    ]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    work = df[required_columns].copy().reset_index(drop=True)

    work["Invoice"] = work["Invoice"].astype("string").str.strip()
    work["StockCode"] = work["StockCode"].astype("string").str.strip()
    work["Quantity"] = pd.to_numeric(work["Quantity"], errors="coerce")
    work["Price"] = pd.to_numeric(work["Price"], errors="coerce")
    work["InvoiceDate"] = pd.to_datetime(
        work["InvoiceDate"], errors="coerce"
    )

    work["_invoice_is_c"] = work["Invoice"].str.startswith(
        "C", na=False
    )
    work["_price_key"] = work["Price"].round(2)

    whole_quantity = (
        work["Quantity"].notna()
        & work["Quantity"].mod(1).eq(0)
    )

    valid_common = (
        whole_quantity
        & work["Customer ID"].notna()
        & work["StockCode"].notna()
        & work["StockCode"].ne("")
        & work["InvoiceDate"].notna()
        & work["Price"].gt(0)
    )

    purchase_mask = (
        valid_common
        & work["Quantity"].gt(0)
        & ~work["_invoice_is_c"]
    )

    cancellation_mask = (
        valid_common
        & work["Quantity"].lt(0)
        & work["_invoice_is_c"]
    )

    # Group purchase and cancellation events by matching key.
    # A cancellation does not say which purchase it reverses. We infer it:
    # same customer, product and price, going back from the latest purchase.
    groups = defaultdict(list)

    for row_pos in work.index[purchase_mask]:
        row = work.iloc[row_pos]

        key = (
            row["Customer ID"],
            row["StockCode"],
            row["_price_key"],
        )

        groups[key].append(
            (
                row["InvoiceDate"],
                0,  # Purchase before cancellation at identical timestamp.
                row_pos,
                int(row["Quantity"]),
                row["Invoice"],
            )
        )

    for row_pos in work.index[cancellation_mask]:
        row = work.iloc[row_pos]

        key = (
            row["Customer ID"],
            row["StockCode"],
            row["_price_key"],
        )

        groups[key].append(
            (
                row["InvoiceDate"],
                1,
                row_pos,
                abs(int(row["Quantity"])),
                row["Invoice"],
            )
        )

    match_records = []

    for key, events in groups.items():
        events.sort(key=lambda event: (event[0], event[1], event[2]))

        available_purchases = []

        for event_date, event_type, row_pos, quantity, invoice in events:

            if event_type == 0:
                available_purchases.append(
                    {
                        "row": row_pos,
                        "invoice": invoice,
                        "remaining": quantity,
                    }
                )
                continue

            remaining_cancellation = quantity

            while remaining_cancellation > 0 and available_purchases:
                # The last item in the list is the most recent purchase (LIFO).
                purchase = available_purchases[-1]

                matched_quantity = min(
                    remaining_cancellation,
                    purchase["remaining"],
                )

                match_records.append(
                    {
                        "purchase_row": purchase["row"],
                        "cancellation_row": row_pos,
                        "purchase_invoice": purchase["invoice"],
                        "cancellation_invoice": invoice,
                        "customer_id": key[0],
                        "stock_code": key[1],
                        "matched_quantity": matched_quantity,
                        "price": key[2],
                    }
                )

                purchase["remaining"] -= matched_quantity
                remaining_cancellation -= matched_quantity

                if purchase["remaining"] == 0:
                    available_purchases.pop()

    matches = pd.DataFrame(match_records, columns=MATCH_COLUMNS)

    # Build unmatched quantities for every C-prefixed negative row.
    # Invalid matching candidates remain unmatched in full.
    matched_by_cancellation = {}

    if not matches.empty:
        matched_by_cancellation = (
            matches.groupby("cancellation_row")["matched_quantity"]
            .sum()
            .to_dict()
        )

    unmatched_records = []

    negative_c_rows = work.index[
        work["_invoice_is_c"] & work["Quantity"].lt(0)
    ]

    for row_pos in negative_c_rows:
        row = work.iloc[row_pos]

        original_quantity = abs(row["Quantity"])
        matched_quantity = matched_by_cancellation.get(row_pos, 0)

        remaining_quantity = max(
            0,
            original_quantity - matched_quantity,
        )

        if remaining_quantity > 0:
            unmatched_records.append(
                {
                    "cancellation_row": row_pos,
                    "cancellation_invoice": row["Invoice"],
                    "customer_id": row["Customer ID"],
                    "stock_code": row["StockCode"],
                    "unmatched_quantity": remaining_quantity,
                    "price": row["Price"],
                }
            )

    unmatched = pd.DataFrame(
        unmatched_records,
        columns=UNMATCHED_COLUMNS,
    )

    return matches, unmatched