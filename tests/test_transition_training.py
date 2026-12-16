import numpy as np

from experiments.math_exp.control_exp.end_to_end import bellman as b
from experiments.math_exp.control_exp.full_control import solver
from experiments.math_exp.control_exp.transition_training import transition as t


def fixture():
    # Incapable marks go to the expensive continuation state only.
    kernel = dict(
        prob=np.array([[[0, 0.3], [0.7, 0]], [[0, 0.9], [0.1, 0]]]),
        used=np.array([0, 39000]),
        limit=np.array([40000, 40000]),
    )
    market = dict(kernels=[kernel], price_cuts=np.array([]))
    states = np.array([[0, 1, 1, 0, 0], [1, 1, 0, 1, 1]])
    fees = np.array([[50, 55, 50, 45, 46], [180, 175, 182, 190, 185]])
    curve = dict(features=["log_q"], center=[0], scale=[1], beta=[-2, 2])
    return market, np.zeros(2, dtype=int), states, fees, np.array([0, 2, 8, 30]), 150.0, curve


def test_joint_branch_and_terminal():
    args = fixture()
    market, _, _, _, tips, penalty, curve = args
    edges = list(t.outcomes(market["kernels"][0], tips, curve))
    assert not edges[0].hit.any() and edges[1].hit[0] == 0
    np.testing.assert_array_equal(edges[1].tip, [-1, 0, 2, 8, 30])
    child = np.array([10, 100])[:, None, None] * np.ones((2, 1, 5))
    cost = sum(e.weight @ e.cost(np.array([50]), child)[:, 0] for e in edges)
    p = edges[1].hit[3]
    np.testing.assert_allclose(cost[0, 3], 0.3 * 100 + 0.7 * (p * 58 + (1 - p) * 10))
    assert not np.isclose(cost[0, 3], 0.7 * p * 58 + (1 - 0.7 * p) * 37)
    assert cost[0, 0] == 37
    scores = t.parity_scores(*args)
    reference = solver.action_scores(*args)
    np.testing.assert_allclose(scores, reference, rtol=1e-13)
    np.testing.assert_array_equal(b.choose_paths(scores, tips), b.choose_paths(reference, tips))
    np.testing.assert_allclose(scores[:, -1, 0], penalty)
    np.testing.assert_allclose(scores[0, -1, 3], 0.7 * p * 54 + (1 - 0.7 * p) * penalty)
    assert np.all(b.choose_paths(scores, tips)[1] == -1)


def test_persistence_bump_and_wait_tie():
    tips = fixture()[4]
    scores = np.array(
        [[[0, 0, 1, 1, 1], [9, 9, 0, 9, 9], [0, 0, 1, 9, 9], [0, 0, 3, 1, 2], [0, 0, 0, 1, 2]]]
    )
    np.testing.assert_array_equal(b.choose_paths(scores, tips), [[-1, 2, 2, 8, 8]])


def test_conditional_root_matches_explicit_reweighted_law():
    market, bands, states, fees, tips, m, curve = fixture()
    base, slope, p = t.basis(market, bands, states, fees, tips, m, curve)
    np.testing.assert_allclose(base, solver.action_scores(*fixture()), atol=1e-12)
    # An explicit new source transitions only to original states.
    kernel = market["kernels"][0]
    aug, _ = t.conditional_roots(kernel)
    candidate = np.array([0.6, 0.25])
    aug["prob"][2:, :, :2] = 0
    aug["prob"][2:, 0, 1] = 1 - candidate
    aug["prob"][2:, 1, 0] = candidate
    expected = solver.action_scores(
        dict(market, kernels=[aug]), bands, states + 2, fees, tips, m, curve
    )
    np.testing.assert_allclose(
        base + (candidate[states] - p)[..., None] * slope, expected, atol=1e-12
    )
    empty = dict(kernel, used=np.array([1, 100]))
    aug, prior = t.conditional_roots(empty)
    assert not prior.any()
    np.testing.assert_array_equal(aug["prob"][:2], aug["prob"][2:])


def test_economic_gradients_and_mask():
    import torch

    from experiments.math_exp.control_exp.transition_training.learn import gradient_check, reweight

    assert gradient_check()["max_error"] < 1e-8
    prior = torch.tensor([0.0, 0.3, 1.0], dtype=torch.float64)
    for x in (-100, 0, 100):
        p = reweight(
            prior, torch.ones((3, 1), dtype=prior.dtype), torch.tensor([x], dtype=prior.dtype)
        )
        assert p[0] == 0 and p[2] == 1 and 0 < p[1] < 1
        if not x:
            torch.testing.assert_close(p, prior, rtol=0, atol=0)
