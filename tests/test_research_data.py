import numpy as np
import torch

from experiments.math_exp.control_exp.distributional_bellman import research_data, sequential
from experiments.math_exp.control_exp.paper_ml_prototypes import inputs
from tests.test_paper_ml_features import _blocks


def test_closed_history_features_preserve_original_signals():
    blocks = _blocks()
    rows = np.arange(20, 33)
    width = inputs(blocks, rows).shape[1]
    means = np.array([[0.2, 0, 0.3, 0.7], [1.5, 1.2, 0.9, 1.9]])
    fit = dict(
        centers=means,
        library=dict(means=means),
        model=torch.nn.Linear(width, 6),
        loc=torch.zeros(width),
        scale=torch.ones(width),
    )
    x = research_data.features(blocks, rows, fit)
    np.testing.assert_array_equal(x[:, :2], sequential.signals(blocks, rows, fit))
    np.testing.assert_allclose(x[:, 6], 2 * blocks.gas_used[rows] / blocks.gas_limit[rows])
    fit["calibration"] = dict(price_cuts=[42], vol_cut=0.5, temperatures=[1.25, 0.75, 0.875, 1.125])
    original = research_data.features(blocks, rows, fit)
    blocks.loc[rows[-1] + 1 :] = -123
    np.testing.assert_array_equal(original, research_data.features(blocks, rows, fit))


def test_temperature_moves_whole_prototype_mass_and_preserves_cdfs():
    p = np.array([[0.1, 0.9], [0.5, 0.5]])
    np.testing.assert_allclose(research_data._temper(p, np.array([0.5, 1]))[0], [1 / 82, 81 / 82])
    np.testing.assert_allclose(research_data._temper(p, 1), p)
    y = np.array([[0, 0.3, 1, 1.7], [2, 2, 1.5, 1.2], [1.4, 0.4, 0.3, 0.2]])
    cdf = research_data._donor_cdf(y, np.array([0, 0, 1]), np.array([1, 2]))
    np.testing.assert_array_equal(cdf[:, :, -1], 1)
    np.testing.assert_array_equal(cdf[0, :, 0], [0.5, 0.5, 0.5, 0])
    np.testing.assert_array_equal(cdf[1, :, 0], [0, 1, 1, 1])


def test_heldout_unseen_and_pooled_probability_with_fractional_marks():
    from experiments.math_exp.control_exp.distributional_bellman.research_forecasts import _coverage

    # One state, two endpoint marks. No training event on upper endpoint, but pooling gives
    # it 1/4 of the mass. A half-way validation header belongs to each endpoint with weight 1/2.
    p = np.array([[[0.75], [0.25]]])
    z = np.array([0])
    record = _coverage(p, (z, z, z, np.array([0.0])), (z, z, z, np.array([0.5])))
    assert record["hard_train_cells"] == 1 and record["raw_unseen_mass"] == 0.5
    assert record["kernel_zero_mass"] == 0
    assert record["assigned_probability"] == 0.5 and record["brier_joint"] == 0.625
