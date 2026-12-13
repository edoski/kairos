import numpy as np
import pytest

from experiments.math_exp.control_exp.temporal_bellman.diagnostics import (
    decision_diagnostics,
    donor_statistics,
    forecast_diagnostics,
)


def test_donor_dependence_distinguishes_identical_marginals():
    positive = np.array([[0, 0, 0, 0], [2, 2, 2, 2]])
    alternating = np.array([[0, 2, 0, 2], [2, 0, 2, 0]])
    donors = np.vstack([positive, alternating])
    labels = np.repeat([0, 1], 2)
    centers = np.ones((2, 4))
    stats = donor_statistics(centers, donors, labels)
    laws = [
        forecast_diagnostics(
            np.repeat([p], 2, axis=0), centers, positive, np.array([3, 0]), statistics=stats
        )
        for p in ([1, 0], [0, 1])
    ]
    good, bad = laws
    for result in laws:
        row = result["marginal"].query("price_band == 'all' and horizon == 1").iloc[0]
        np.testing.assert_allclose(
            [row.bias, row.mean_conditional_variance, row.crps_midpoint40, row.ece_at_1],
            [0, 1, 0.5, 0],
        )
        assert (
            result["calibration"]
            .query("price_band == 'all' and horizon == 1 and threshold == 1")
            .n.sum()
            == 2
        )
    mask = "price_band == 'all' and horizon_i == 1 and horizon_j == 2"
    assert good["dependence"].query(mask).iloc[0].variogram_score == 0
    assert np.isclose(bad["dependence"].query(mask).iloc[0].variogram_score, 2)
    assert (
        good["dependence"].query(mask).iloc[0].joint_brier
        < bad["dependence"].query(mask).iloc[0].joint_brier
    )


def test_invalid_probabilities_and_donors():
    center = np.ones((1, 4))
    with pytest.raises(ValueError, match="Invalid prototype probabilities"):
        forecast_diagnostics([[0.5]], center, center, np.array([0]))
    with pytest.raises(ValueError, match="Donor label"):
        donor_statistics(center, center, np.array([1]))


def test_costly_wait_uses_the_same_policy_suffix():
    fees = np.array([[10, 13, 1, 1, 1], [10, 8, 1, 1, 1]])
    # Both origins wait once, then stop. Later prices are known only after the actual decisions.
    q = np.array([[9, 15, 2, 2], [9, 15, 2, 2]])
    diagnostics = decision_diagnostics(fees, q, [7, 9, 11], np.array([2, 2]))
    root = diagnostics.query(
        "opportunity == 1 and grouping == 'initial_price_quartile' and population == 'reached'"
    ).iloc[0]
    assert root["group"] == "3"
    assert root.predicted_margin_wei == -1
    assert root.realized_margin_wei == 0.5
    assert root.costly_fraction_of_wait == 0.5
    assert root.wait_loss_if_costly_wei == 3
