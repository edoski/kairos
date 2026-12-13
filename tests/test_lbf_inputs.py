import numpy as np

from experiments.math_exp.control_exp.laurent_benchmark.inputs import event_clocks


def test_cutoff_header_and_late_receipt_clocks():
    headers = np.array([10000, 22000, 34000, 46000])
    arrivals = np.array([11000, 11001, 22000, 22001, 36000, 48000, 35000])
    height = np.array([100, 101, 101, 101, 101, 101, 1000])
    receipt_time = np.array([10000, 22000, 22000, 22000, 22000, 20000, 0])
    decision, closure, mined, aligned, known = event_clocks(
        arrivals, height, receipt_time, headers, 100
    )
    np.testing.assert_array_equal(decision, [0, 1, 1, 1, 3, 4, 2])
    np.testing.assert_array_equal(closure, [1, 1, 1, 2, 3, 4, 3])
    np.testing.assert_array_equal(known, [0, 1, 1, 1, 3, -1, -1])
    assert np.all(known[aligned] >= mined[aligned])
    assert np.all(known[aligned] >= decision[aligned])


def test_score_leaves_unknown_hash_censored_and_bounds_brier():
    import pandas as pd

    from experiments.math_exp.control_exp.laurent_benchmark.inputs_calibration import score

    rows = pd.DataFrame(
        {"p_pred": [0.25, 0.75], "y5": [np.nan, 1], "parent_height": [1, 2], "hour": [25, 25]}
    )
    result = score(rows, np.array([24, 25, 26]))
    assert result["unknown"] == 1
    assert result["lower"] == 0.5 and result["upper"] == 1
    assert result["brier_lower"] == 0.25**2
    assert result["brier_upper"] == (0.25**2 + 0.75**2) / 2
    assert result["lower95"] == 0.5 and result["upper95"] == 1


def test_bid_distance_and_multiplicity_at_edges():
    from experiments.math_exp.control_exp.laurent_benchmark.inputs_calibrated_support import (
        signed_support,
    )

    distance, counts, bracket = signed_support([0, 5, 8, 9, 10, 20, 100], [5, 5, 10, 20])
    np.testing.assert_array_equal(distance, [5, 0, 2, 1, 0, 0, 80])
    np.testing.assert_array_equal(counts, [0, 2, 0, 0, 1, 1, 0])
    np.testing.assert_array_equal(bracket, [False, True, True, True, True, True, False])
