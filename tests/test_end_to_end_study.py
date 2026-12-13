import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.end_to_end.study import (
    INC,
    held_quotes,
    matched_table,
    matching_rule,
    support_bounds,
)


def test_support_bounds_at_unknown_attempt_and_terminal():
    probs = np.array([[0, 0.3, 0.5, 0, 0], [0, 0, 0, 0, 0.0]])
    bids = np.array([[-1, 0, 2, 2, 2], [-1] * 5])
    supported = np.ones_like(probs, dtype=bool)
    supported[:, 1] = False
    result = support_bounds(probs, supported, bids, np.ones_like(probs) * 3, 10)
    np.testing.assert_allclose(result.objective_lower, [3, 10])
    np.testing.assert_allclose(result.objective_upper, [7.5, 10])
    np.testing.assert_allclose(result.inclusion_lower, [0.5, 0])
    np.testing.assert_allclose(result.inclusion_upper, [1, 0])
    np.testing.assert_allclose(result.paid_lower, [2.5, 0])


def test_submit_timing_cap_and_never():
    array = held_quotes([2, 6], [8, 1], 6.7)
    np.testing.assert_array_equal(array, [[-1, 6, 6, 6, 6], [-1] * 5])
    with pytest.raises(ValueError):
        held_quotes([0], [1], 3)


def test_matching_uses_validation_weights_even_if_test_moves():
    def measurements(values):
        rows = []
        for name, value in zip(
            ["bellman_ar", "bellman_sequential", "laurent_80", "laurent_90", "laurent_95"],
            values,
            strict=True,
        ):
            for i, day in enumerate(["2026-07-20", "2026-07-21"]):
                rows.append(
                    dict(
                        policy=name,
                        origin=i,
                        day=day,
                        base_paid=value,
                        priority_paid=0,
                        penalty=0,
                        **dict(zip(INC, [value, 0, 0, 0, 0], strict=True)),
                    )
                )
        return pd.DataFrame(rows)

    rule = matching_rule(measurements([0.85, 0.99, 0.7, 0.8, 0.9]))
    assert rule[0]["left"] == "laurent_90"
    assert rule[0]["right_weight"] == pytest.approx(0.5)
    assert rule[1]["left"] is None
    results = matched_table(measurements([0.85, 0.99, 0.7, 0.6, 0.7]), rule)
    assert results.loc[results.metric.eq("inclusion"), "delta"].item() == pytest.approx(0.2)
