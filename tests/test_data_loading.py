import pandas as pd
import pytest

from src.data_loading import remove_sheet_overlap


def sheet(rows):
    frame = pd.DataFrame(rows, columns=["Invoice", "InvoiceDate"])
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"])
    return frame


def test_shared_rows_are_kept_once():
    first = sheet([("1", "2010-11-30"), ("2", "2010-12-01")])
    second = sheet([("2", "2010-12-01"), ("3", "2010-12-10")])

    combined, removed = remove_sheet_overlap(first, second)

    assert list(combined["Invoice"]) == ["1", "2", "3"]
    assert list(removed["Invoice"]) == ["2"]


def test_repeats_inside_one_sheet_are_not_removed():
    first = sheet([("1", "2010-12-01"), ("1", "2010-12-01")])
    second = sheet([("1", "2010-12-01"), ("1", "2010-12-01"), ("3", "2010-12-10")])

    combined, _ = remove_sheet_overlap(first, second)

    assert list(combined["Invoice"]) == ["1", "1", "3"]


def test_different_overlap_stops_the_pipeline():
    first = sheet([("1", "2010-12-01")])
    second = sheet([("9", "2010-12-01")])

    with pytest.raises(ValueError):
        remove_sheet_overlap(first, second)
