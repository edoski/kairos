import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from experiments.math_exp.control_exp.laurent_benchmark import calibrated


def test_monotone_minimum_boundaries_and_cap():
    sample = np.stack((np.zeros(100, dtype=int), np.full(100, 4)))
    model = dict(beta=[0.0, 0.6, 0.5], max_train_q=1_000_000)
    for alpha in (0.01, 0.5, 0.99):
        q, feasible, p = calibrated.fee_search(sample, alpha, model, cap=8)
        for i, trace in enumerate(sample):
            bids = np.arange(9)
            success = (trace[:, None] <= bids).sum(axis=0)
            explicit = expit(
                0.6 * np.log((success + 0.5) / (100 - success + 0.5)) + 0.5 * np.log1p(bids / 1e6)
            )
            meets = np.flatnonzero(explicit >= alpha)
            assert q[i] == (meets[0] if len(meets) else 8)
            assert feasible[i] == bool(len(meets))
            assert p[i] == pytest.approx(explicit[q[i]])


def test_train_constraints_and_censoring():
    frame = pd.DataFrame(
        dict(
            successes=[1, 50, 80, 90, 100],
            q_wei=[0, 1000, 0, 1000, 100000000],
            y5=[0, 0, 1, 1, np.nan],
        )
    )
    fit = calibrated.fit(frame)
    assert fit["known"] == 4 and fit["total"] == 5 and fit["max_train_q"] == 1000
    assert min(fit["beta"][1:]) >= 0
    assert np.diff(calibrated.probability(np.arange(101), np.arange(101), fit)).min() >= 0
    with pytest.raises(ValueError, match="training period"):
        calibrated.train_day("2026-07-20")


def test_queue_physically_impossible_remains_impossible_after_calibration():
    empty = np.full((2, 100), np.iinfo(np.int64).max // 2)
    empty[1, :25] = 0
    q, feasible, p = calibrated.fee_search(
        empty, 0.8, dict(beta=[25.0, 0.0, 0.0], max_train_q=0), cap=7
    )
    np.testing.assert_array_equal(q, [7, 7])
    np.testing.assert_array_equal(feasible, [False, False])
    np.testing.assert_allclose(p, [0.0, 0.25])
