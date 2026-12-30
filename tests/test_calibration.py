import pandas as pd

from src.calibration import calibrate_split, expected_calibration_error


def test_error_is_zero_when_predictions_match_reality():
    assert expected_calibration_error([1, 0, 1, 0], [0.5] * 4) == 0


def test_error_measures_the_gap():
    assert round(expected_calibration_error([0, 0], [0.8, 0.8]), 2) == 0.8


def test_no_calibration_with_only_one_earlier_window():
    train = pd.DataFrame({"cutoff": pd.to_datetime(["2010-09-10"] * 2)})
    assert calibrate_split(train, train) is None
