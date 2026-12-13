import numpy as np

from experiments.math_exp.control_exp.end_to_end.bellman import (
    choose_paths,
    inclusion,
    parameters,
    price_grids,
    seq_scores,
    values,
)


def test_persistent_bid_terminal_and_wait_tie():
    G = np.array([[20, 6, 8], [20, 20, 21]])
    np.testing.assert_equal(values(np.array([20, 20]), G), [[6, 6, 6, 8], [20, 20, 20, 21]])
    u = values(np.array([20, 20]), G)[:, 1:]
    p = np.array([[0, 0.2, 0.7], [0, 0.8, 0.9]])
    np.testing.assert_allclose((p * [10, 11, 13] + (1 - p) * u).mean(0), [13, 9.9, 12.65])
    table = np.array([[[0, 1, 1, 1], [9, 9, 9, 9], [8, 3, 2, 1], [0, 0, 0, 9], [0, 0, 0, 5]]])
    np.testing.assert_equal(choose_paths(table, np.array([0, 1, 3])), [[-1, -1, 3, 3, 3]])


def test_frozen_joint_transition_integrates_and_charges_only_if_included():
    tips = np.array([0, 5])
    curve = dict(features=["log_q"], beta=[0.0, 0.0], center=[0.0], scale=[1.0])
    # At below gas requirement, the child moves to s1 without inclusion. At s1 all gas marks fit.
    prob = np.array([[[0.0, 0.5], [0.5, 0]], [[0.0, 0.0], [0.0, 1.0]]])
    kernel = dict(
        prob=prob,
        used=np.array([0, 50000]),
        limit=np.array([100000] * 2),
        cuts1=np.array([0.5]),
        cuts2=np.empty((2, 0)),
    )
    s = np.zeros((2, 5, 2))
    s[1] = 1
    scores = seq_scores(
        np.full((2, 5), 100.0), s, dict(price_cuts=[], kernels=[kernel]), tips, 200.0, curve, False
    )
    np.testing.assert_allclose(scores[:, -1], [[200, 175, 176.25], [200, 150, 152.5]])
    # With one more block, a failed empty-mark transition reaches state 1, with price reduced by 12.
    # Allow under one wei from interpolating across integer EIP-1559 rounding.
    np.testing.assert_allclose(
        scores[0, -2, 1], 0.25 * 100 + 0.25 * 175 + 0.5 * (0.5 * 88 + 0.5 * 200), atol=0.3
    )


def test_grid_and_fit_invariance():
    small = price_grids(np.array([4e7]), 1 / 32)
    big = price_grids(np.array([2e7, 8e7]), 1 / 32)
    for a, b in zip(small, big, strict=True):
        assert np.isin(a, b).all()
    for k in (3, 4, 5):
        penalty, bids = parameters(k)
        assert bids[0] == 0 and bids[-1] == int(penalty)
    p = inclusion(
        np.array([0, 10, 100]),
        5,
        0,
        1,
        dict(features=["log_q"], beta=[0, 1], center=[0], scale=[1]),
    )
    assert np.all(np.diff(p) > 0)


def test_conditional_mark_survival_changes_continuation_state():
    from scipy.special import expit

    from experiments.math_exp.control_exp.end_to_end.bellman_conditional import conditional_scores

    # All source cells draw equally a low gas child or a high gas child. Current fullness matters
    # at the second decision, which must retain the NON-inclusion-weighted distribution of marks.
    q = np.array([0])
    prob = np.array([[[0.5], [0.5]]])
    kernel = dict(
        prob=prob,
        used=np.array([25000, 75000]),
        limit=np.array([100000] * 2),
        cuts1=np.array([]),
        cuts2=np.empty((1, 0)),
    )
    s = np.zeros((1, 5, 2))
    curve = dict(
        features=["x", "target_x"], beta=[-3.0, 1.0, 1.0], center=[0.0, 0.0], scale=[1.0, 1.0]
    )
    score = conditional_scores(
        np.full((1, 5), 100),
        np.full((1, 5), 50000),
        np.full((1, 5), 100000),
        s,
        dict(price_cuts=[], kernels=[kernel]),
        q,
        200.0,
        curve,
        False,
    )
    xp = np.array([0.5, 1.5])
    pi = expit(-3 + 1 + xp)
    observed_last = (pi * 100 + (1 - pi) * 200).mean()
    np.testing.assert_allclose(score[0, -1], [200, observed_last])
    future_pi = expit(-3 + xp[:, None] + xp)
    fee = np.array([94, 106])
    after_fail = (future_pi * fee[:, None] + (1 - future_pi) * 200).mean(axis=1)
    np.testing.assert_allclose(
        score[0, -2], [after_fail.mean(), (pi * 100 + (1 - pi) * after_fail).mean()], atol=0.2
    )
