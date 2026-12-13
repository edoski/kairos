import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.end_to_end.execution import CELL_SHAPE, ExecutionEnvironment


def environment():
    blocks = pd.DataFrame(
        {
            "timestamp": np.arange(20) * 12,
            "gas_used": 50000,
            "gas_limit": 100000,
            "base_fee_per_gas": np.arange(20) * 1000 + 1000,
        },
        index=np.arange(100, 120),
    )
    table = pd.MultiIndex.from_product(
        [range(n) for n in CELL_SHAPE], names=["a", "b", "x", "q"]
    ).to_frame(index=False)
    table = table.assign(
        p=np.where(table.a == 0, 0.6, 0.3),
        parents=10,
        groups=30,
        age_min=1,
        age_max=60000,
        q_min=0,
        q_max=10000,
        base_min=0,
        base_max=100000,
    )
    return ExecutionEnvironment(blocks, table, 1000)


def test_absorbing_deadline_and_decompositions():
    e = environment()
    h = np.array([101, 102, 103])
    q = np.array([[-1, -1, -1, -1, -1], [-1, -1, -1, -1, 0], [1000, 1000, 1000, 1000, 1000]])
    M = 1000000
    exact = e.replay(h, q, M, "model", mode="compact")
    assert exact.loc[0, "penalty"] == M / 1e9
    assert np.isnan(exact.loc[0, "submit_step"])
    assert exact.loc[1, "submit_step"] == 5
    assert exact.loc[1, "inc_5"] == 0.6
    assert exact.loc[1, "priority_paid"] == 0
    np.testing.assert_allclose(
        exact.loc[2, [f"inc_{j}" for j in range(1, 6)]].to_numpy(float),
        [0.6, 0.4 * 0.3, 0.4 * 0.7 * 0.3, 0.4 * 0.7**2 * 0.3, 0.4 * 0.7**3 * 0.3],
    )
    long = e.replay(h, q, M, "model", mode="exact")
    np.testing.assert_allclose(long.groupby("origin").outcome_weight.sum(), 1)
    for col in ["base_paid", "priority_paid", "penalty"]:
        np.testing.assert_allclose(
            exact[col], (long[col] * long.outcome_weight).groupby(long.origin).sum()
        )
    np.testing.assert_allclose(
        e.replay(h, q, M, "model", mode="compact", shared_rank=True).inc_2, 0
    )


def test_shared_draws_unchanged_under_reordering_and_probability_limits():
    e = environment()
    h = np.array([101, 102])
    q = np.array([[0, 0, 500, 500, 500], [0, 0, 500, 500, 500]])
    p, seen = e.hazards(h, q)
    assert (~seen[:, 0]).all() and (p[:, 2] == 0.3).all()
    assert (e.hazards(h, q, age_reset=True)[0][:, 2] == 0.6).all()
    a = e.replay(h, q, 1000, "a", mode="crn", draws=250)
    b = e.replay(h[::-1], q[::-1], 1000, "b", mode="crn", draws=250)
    keys = ["origin", "draw"]
    pd.testing.assert_series_equal(
        a.set_index(keys).include_step.sort_index(), b.set_index(keys).include_step.sort_index()
    )
    e.gas = e.gas.copy()
    e.gas[2] = 0
    assert e.probability(101, 0, 0) == (0, True)
    with pytest.raises(ValueError):
        e.hazards([101], [[0, 0, -1, -1, -1]])
    with pytest.raises(ValueError):
        e.hazards([101], [[1000, 0, 0, 0, 0]])
