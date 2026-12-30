"""Step 1: read both Excel sheets and remove the rows they share."""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "online_retail_II.xlsx"


def remove_sheet_overlap(first, second):
    """Both sheets contain early December 2010. Keep the first sheet's copy.

    Stops with an error if the two copies are not identical.
    """
    # The overlap is the period that appears in both sheets.
    # Comparing the two copies first proves that dropping one loses nothing.
    start, end = second["InvoiceDate"].min(), first["InvoiceDate"].max()
    in_first = first[first["InvoiceDate"].between(start, end)]
    in_second = second[second["InvoiceDate"].between(start, end)]

    def ordered(frame):
        return frame.sort_values(list(frame.columns)).reset_index(drop=True)

    if not ordered(in_first).equals(ordered(in_second)):
        raise ValueError("The overlapping rows are not identical in both sheets.")

    combined = pd.concat([first, second[second["InvoiceDate"] > end]], ignore_index=True)
    return combined, in_second


def load_transactions(path=DATA_PATH):
    """Return (all transactions without the overlap, the removed rows)."""
    # Codes are read as text, so 'C489449' and '85123A' are not mangled.
    text_columns = {"Invoice": str, "StockCode": str}
    sheets = pd.read_excel(path, sheet_name=None, dtype=text_columns)
    return remove_sheet_overlap(sheets["Year 2009-2010"], sheets["Year 2010-2011"])


if __name__ == "__main__":
    data, removed = load_transactions()
    print(f"Rows kept:    {len(data):,}")
    print(f"Rows removed: {len(removed):,}")
    print(f"Value removed: {(removed['Quantity'] * removed['Price']).sum():,.2f}")
