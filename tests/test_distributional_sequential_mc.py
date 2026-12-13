import numpy as np

from experiments.math_exp.control_exp.distributional_bellman.sequential_mc import (
    expected_fullness,
    simulate,
)
from kairos.temporal import _forming_child_base_fee


def test_joint_simulation_obeys_conditional_marks_and_hard_stopping():
    # Alternating successors reveal their next mark. The two initial states differ.
    kernel = dict(prob=np.zeros((2, 2, 2)), used=np.array([0, 100]), limit=np.array([100, 100]))
    kernel["prob"][0, 0, 1] = kernel["prob"][1, 1, 0] = 1.0
    initial = np.array([0, 1])
    paid, paths, _ = simulate(kernel, initial, np.array([100, 100]), 64, np.random.default_rng(42))
    expected = expected_fullness(kernel, initial)
    np.testing.assert_array_equal(expected, [[0, 2, 0, 2], [2, 0, 2, 0]])
    np.testing.assert_array_equal(paths, np.broadcast_to(expected[:, None, :], paths.shape))
    for i, marks in enumerate(expected):
        trajectory = [100]
        for x in marks:
            trajectory.append(_forming_child_base_fee(trajectory[-1], int(50 * x), 100))
        # Under deterministic transitions the minimum along the chain is attainable.
        assert np.all(paid[i] == min(trajectory))
