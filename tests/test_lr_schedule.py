"""Small deterministic checks for plateau timing and paired KAIROS reductions."""

import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.lr_schedule.results import (
    METRICS,
    Days,
    diagnostics,
    outcomes,
    pairs,
)
from experiments.math_exp.control_exp.lr_schedule.train import advance
from experiments.math_exp.control_exp.lr_schedule.verify import verify_bootstrap


def test_cut_exactly_at_five_and_minimum_improvement():
    state = (0.22, 0, 0.001)
    for count in range(1, 5):
        state = advance(0.219991, *state)
        assert state == (0.22, count, 0.001)
    state = advance(0.22 - 1e-5, *state)
    assert state == (0.22 - 1e-5, 0, 0.001)
    for i in range(1, 51):
        state = advance(0.22, *state)
        assert state == (0.22 - 1e-5, i % 5, max(1e-5, 0.001 / (2 ** (i // 5))))


def test_paired_days_and_diagnostics():
    rng = np.random.default_rng(2027)
    day = np.repeat(np.arange(14), rng.integers(10, 30, size=14))
    n = len(day)
    fees = np.tile([8, 5, 5, 7, 9], (n, 1))
    first = np.where(np.arange(n) % 2 == 0, 1, 2)
    second = np.where(np.arange(n) % 3 == 0, 1, 3)

    def frame(off):
        margins = np.where(off[:, None] == np.arange(1, 5), 0.01, -0.01)
        df = pd.DataFrame(margins, columns=[f"margin_{j}" for j in range(1, 5)])
        df = df.assign(
            offset=off,
            kernel_cell=off,
            price_band=1,
            encoder_crps=rng.random(n),
            kernel_crps=rng.random(n),
        )
        return outcomes(df, fees)

    left, right = frame(first), frame(second)
    assert (right.accuracy_pp == 0).all() and (right.regret_wei[second == 3] == 0).all()
    result = pairs(Days(day * 86400), left, right, {})
    diff = left[list(METRICS)] - right[list(METRICS)]
    grouped = diff.groupby(day)
    verify_bootstrap(grouped.mean().assign(n=grouped.size()), result)
    diag = {r["group"]: r for r in diagnostics(left, right, {})}
    assert diag["all"]["block_changed"] == np.sum(first != second)
    assert diag["all"]["first_changed"] == np.sum((first == 1) != (second == 1))
    assert diag["all"]["contribution_wei"] == result["cost_wei_delta"]
