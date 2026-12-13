import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.distributional_bellman.capacity_conditional import (
    PSEUDOCOUNT,
    conditional_weights,
    volatility,
)
from experiments.math_exp.control_exp.distributional_bellman.capacity_validation import diagnostics


def test_conditional_donors_preserve_prototype_mass_and_closed_history():
    counts = np.array([[30, 40, 50, 60], [10, 20, 25, 30]])
    prior = np.array([[0.2, 0.8], [0.4, 0.6]])
    weights = conditional_weights(prior, counts, np.array([3, 0])).reshape(2, 2, 4)
    np.testing.assert_allclose(weights.sum(axis=2), prior)
    shrink = PSEUDOCOUNT / (PSEUDOCOUNT + counts[0, 3])
    expected = prior[0, 0] * (1 - shrink + shrink * counts[0, 3] / counts[0].sum())
    np.testing.assert_allclose(weights[0, 0, 3], expected)
    assert np.all(weights > 0)

    blocks = pd.DataFrame({"gas_used": np.arange(30), "gas_limit": 30})
    rows = np.array([19, 21, 22])
    original = volatility(blocks, rows)
    blocks.loc[23:, "gas_used"] = 0
    np.testing.assert_array_equal(volatility(blocks, rows), original)
    np.testing.assert_allclose(original[0], np.std(2 * np.arange(20) / 30))


def test_forecast_diagnostics_for_enumerable_dependent_law():
    paths = np.array([[0.5, 1.5, 0.5, 1.5], [1.5, 0.5, 1.5, 0.5]])
    p = np.full((2, 2), 0.5)
    marginal, dependence = diagnostics(paths, np.array([0, 1]), p, paths)
    np.testing.assert_allclose(marginal.bias, 0)
    np.testing.assert_allclose(marginal.crps_grid, 0.25)
    np.testing.assert_allclose(marginal.avg_predictive_variance, marginal.residual_mse)
    np.testing.assert_allclose(marginal.ece_le_1, 0)
    np.testing.assert_allclose(marginal.interval_observed_coverage, 1.0)
    np.testing.assert_allclose(marginal.interval_predictive_mass, 1.0)
    np.testing.assert_allclose(dependence.cov_error, 0.0)
    assert dependence.avg_residual_cross.iloc[0] == -0.25
