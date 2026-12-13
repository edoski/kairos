import numpy as np
import pytest

from experiments.math_exp.control_exp.laurent_benchmark.evaluate import account, draw_means


def test_cost_latency_terminal_and_crn():
    bids = np.array([[-1, -1, 50, 50, 90], [-1] * 5, [0] * 5])
    mass = np.array([[0, 0, 0.4, 0, 0.1], [0.0] * 5, [1.0, 0, 0, 0, 0]])
    fees = np.ones_like(bids) * 100
    times = np.broadcast_to(np.arange(6) * 12000, (3, 6))
    result = account(mass, np.ones_like(bids, bool), bids, fees, times, 2e9, 3e9)
    np.testing.assert_allclose(result["paid"] * 1e9, [79, 0, 100])
    np.testing.assert_allclose(result["pending"], [0.5, 0, 0])
    np.testing.assert_allclose(result["penalty_common"], [1, 2, 0])
    np.testing.assert_allclose(result["objective_policy_M"], [1.5 + 79e-9, 3, 100e-9])
    np.testing.assert_allclose(result["submit_seconds"], [24, np.nan, 0])
    np.testing.assert_allclose(result["latency_sec_numerator"], [0.4 * 35 + 0.1 * 59, 0, 11])
    np.testing.assert_allclose(
        result["submit_to_inclusion_sec_numerator"], [0.4 * 11 + 0.1 * 35, 0, 11]
    )
    uniforms = np.full((3, 4, 5), 0.5)
    certain = np.array([[0, 0, 1, 1, 1], [0] * 5, [1] * 5])
    expected = draw_means(uniforms, certain, bids, fees, 2e9)
    np.testing.assert_allclose(
        expected, np.broadcast_to([2 / 3, 250e-9 / 3, (250e-9 + 2) / 3], (4, 3))
    )


def test_refuse_payment_before_submit():
    with pytest.raises(ValueError, match="First-hit"):
        account(
            np.full((1, 5), 0.05),
            np.ones((1, 5), bool),
            np.full((1, 5), -1),
            np.ones((1, 5)),
            np.arange(6)[None, :] * 12000,
            100,
            100,
        )


def test_common_action_prefix_bounds_are_tighter_than_independent_response():
    from experiments.math_exp.control_exp.laurent_benchmark.evaluate_bounds import contrast

    qa = np.array([[1, 1, 1, 1, 1], [1, 1, 2, 2, 2]])
    qb = np.ones_like(qa)
    p = np.full((2, 5), 0.5)
    free = np.zeros_like(qa, bool)
    fixed = free.copy()
    fixed[:, :2] = True
    lower, upper = contrast(qa, qb, p, p, fixed, fixed, qa / 10, qb / 10, 0)
    # Same action throughout implies exactly zero; only 1/4 survives slot two.
    np.testing.assert_allclose(lower, [0, -0.025])
    np.testing.assert_allclose(upper, [0, 0.05])
