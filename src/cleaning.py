"""Step 2: remove unusable rows, one reason at a time."""
import pandas as pd

# Codes that are fees, postage, adjustments or tests rather than goods.
# Every code was checked against its description. Other odd-looking codes
# (PADS, SP1002, DCGS...) describe real items, so they stay.
NON_PRODUCT_CODES = {
    "POST": "postage", "DOT": "postage", "C2": "postage", "C3": "postage",
    "M": "manual entry",
    "D": "discount",
    "S": "samples",
    "BANK CHARGES": "fee", "AMAZONFEE": "fee", "CRUK": "charity commission",
    "ADJUST": "accounting adjustment", "ADJUST2": "accounting adjustment",
    "B": "accounting adjustment",
    "TEST001": "test record", "TEST002": "test record",
    "GIFT": "gift voucher",
}


def non_product_reason(stock_code):
    """Return why a code is not merchandise, or a missing value if it is."""
    code = stock_code.astype("string").str.strip().str.upper()
    reason = code.map(NON_PRODUCT_CODES)
    return reason.mask(code.str.startswith("GIFT_", na=False), "gift voucher")


def clean_transactions(data, overlap):
    """Apply the removal rules in order. Each row is removed at most once.

    Returns (clean sales and cancellations, waterfall table).
    """
    everything = pd.concat([data, overlap], ignore_index=True)
    value = everything["Quantity"] * everything["Price"]
    is_overlap = everything.index >= len(data)

    invoice = everything["Invoice"].astype("string").str.strip()
    is_c = invoice.str.startswith("C", na=False)
    quantity = everything["Quantity"]

    # Order matters: a row is counted under the first rule it breaks,
    # so the removed rows add up exactly to raw minus clean.
    rules = [
        ("Repeated in both sheets", pd.Series(is_overlap, index=everything.index)),
        ("Missing Customer ID", everything["Customer ID"].isna()),
        ("Not a product (fees, postage etc.)", non_product_reason(everything["StockCode"]).notna()),
        ("Price is zero or negative", ~(everything["Price"] > 0)),
        ("Quantity and invoice type disagree", ~(((quantity > 0) & ~is_c) | ((quantity < 0) & is_c))),
    ]

    keep = pd.Series(True, index=everything.index)
    steps = [("Raw rows", len(everything), value.sum())]
    for reason, rule in rules:
        removed = keep & rule
        steps.append((f"Removed: {reason}", -int(removed.sum()), -value[removed].sum()))
        keep &= ~removed
    steps.append(("Clean sales and cancellations", int(keep.sum()), value[keep].sum()))

    waterfall = pd.DataFrame(steps, columns=["step", "rows", "revenue"])

    # Cancellations (negative rows) stay in, to be matched to purchases next.
    clean = everything[keep].reset_index(drop=True)
    clean["StockCode"] = clean["StockCode"].astype("string").str.strip().str.upper()
    return clean, waterfall
