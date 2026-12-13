import numpy as np
import pytest

from experiments.math_exp.control_exp.distributional_bellman.sequential import integer_wait
from experiments.math_exp.control_exp.end_to_end.bellman import choose_paths
from experiments.math_exp.control_exp.full_control.solver import action_scores


def market(mu, gas):
    kernel = dict(prob=np.asarray(mu), used=np.array(gas), limit=np.array([100_000] * len(gas)))
    return dict(kernels=[kernel], price_cuts=[])


def constant_curve(logit):
    return dict(features=["log_q"], beta=[logit, 0.0], center=[0.0], scale=[1.0])


def test_two_steps_joint_mark_persistence_and_terminal():
    # State 0 goes half to empty / state 1, half to target / state 0.
    # State 1 produces target gas with certainty. On feasible marks pi = 1/2.
    model = market([[[0.0, 0.5], [0.5, 0]], [[0, 0], [0, 1]]], [0, 50_000])
    states = np.repeat([[0], [1]], 5, axis=1)
    fees = np.full((2, 5), 100)
    tips = np.array([0, 5])
    score = action_scores(model, [0, 0], states, fees, tips, 200, constant_curve(0))
    np.testing.assert_allclose(score[:, 4], [[200, 175, 176.25], [200, 150, 152.5]])
    # Keeping q=5 after failure costs 176.25 at state 0 on the last slot.
    # At state 1 it costs (88+5+200)/2. A downgrade would incorrectly save 5/2.
    expected_keep = 0.25 * 105 + 0.25 * 176.25 + 0.5 * (88 + 5 + 200) / 2
    expected_wait = 0.5 * 175 + 0.5 * (88 + 200) / 2
    np.testing.assert_allclose(score[0, 3, [0, 2]], [expected_wait, expected_keep], atol=0.3)
    # Marginalizing child gas before multiplying by survival gives a different value.
    wrong_keep = 0.25 * 105 + 0.75 * (176.25 + (88 + 5 + 200) / 2) / 2
    assert abs(wrong_keep - score[0, 3, 2]) > 1


def test_certain_inclusion_zero_tip_recovers_timing_and_post_wait_cutoff():
    model = market([[[1.0, 0], [0, 0]], [[0, 0], [0, 1.0]]], [25_000, 75_000])
    ids = np.repeat([[0], [1]], 5, axis=1)
    prices = np.array(
        [[12_000, 11_250, 10_547, 9_888, 9_270], [9_000, 9_562, 10_159, 10_793, 11_467]]
    )
    args = (np.array([0]), 100_000, constant_curve(50))
    score = action_scores(model, [0, 0], ids, prices, *args)
    np.testing.assert_array_equal(choose_paths(score, args[0]), [[-1, -1, -1, -1, 0], [0] * 5])
    timing = integer_wait(model["kernels"][0])
    for i, row in enumerate(prices):
        for d, fee in enumerate(row[:-1]):
            wait = timing(5 - d, int(fee))[ids[i, d]]
            # The full controller interpolates EIP-1559 integer updates on its fixed lattice.
            assert abs(score[i, d, 0] - wait) <= 5 - d
            assert (score[i, d, 1] < score[i, d, 0]) == (fee < wait)
    changed_ids, changed_prices = ids.copy(), prices.copy()
    changed_ids[:, 3:] = 1 - ids[:, 3:]
    changed_prices[:, 3:] *= 2
    changed = action_scores(model, [0, 0], changed_ids, changed_prices, *args)
    np.testing.assert_allclose(score[:, :3], changed[:, :3], rtol=0, atol=1e-8)


def test_guards_probability_mass_band_and_state():
    model = market([[[0.99]]], [50_000])
    ids = np.zeros((1, 5), dtype=int)
    prices = np.full((1, 5), 100)
    args = (np.array([0]), 200, constant_curve(0))
    with pytest.raises(ValueError, match="joint transition"):
        action_scores(model, [0], ids, prices, *args)
    model["kernels"][0]["prob"][:] = 1
    with pytest.raises(ValueError, match="encoded state"):
        action_scores(model, [0], ids + 1, prices, *args)
    with pytest.raises(ValueError, match="origin band"):
        action_scores(model, [1], ids, prices, *args)


def test_identical_timing_values_allow_two_different_tie_actions():
    model = market([[[1.0]]], [50_000])
    ids = np.zeros((1, 5), dtype=int)
    prices = np.full((1, 5), 100)
    tips = np.array([0])
    score = action_scores(model, [0], ids, prices, tips, 200, constant_curve(50))
    np.testing.assert_allclose(score[0, :-1], 100, atol=1e-10)
    np.testing.assert_array_equal(choose_paths(score, tips), [[-1, -1, -1, -1, 0]])
    np.testing.assert_equal(integer_wait(model["kernels"][0])(5, 100), [100])
