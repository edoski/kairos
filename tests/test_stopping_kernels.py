import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp import stopping_kernels as kernels
from experiments.math_exp.control_exp.paper_beta_fit import BetaFit
from experiments.math_exp.control_exp.paper_timing_policy import FullnessFit


def parents(gas, limit=60_000_000, base=100_000_000):
    return pd.DataFrame({"gas_used": gas, "gas_limit": limit, "base_fee_per_gas": base})


def test_observable_branch_and_information_value(monkeypatch):
    # At the root: empty/full equally likely. After empty: next full with p=.8;
    # after full: next full with p=.2. The decision observes only the first draw.
    def probabilities(fit, share, base, edges):
        full = 0.8 - 0.6 * share
        out = np.zeros((len(share), len(edges) + 1))
        out[:, 0], out[:, -1] = 1 - full, full
        return out

    monkeypatch.setattr(kernels, "_cell_probabilities", probabilities)
    grid = kernels.solve_grid(None, [1e7, 1e9], resolution=64)
    forecast = grid.predict(parents([30_000_000]))
    time_zero_costs = forecast["committed_wei"][0, :3] / 1e8
    np.testing.assert_allclose(time_zero_costs, [1, 1, (0.940625 + 1.040625) / 2], atol=1e-7)
    value = forecast["wait_wei"][0, 1] / 1e8
    assert value == pytest.approx((0.875 + 1.040625) / 2, abs=1e-7)
    assert 0.9203125 < value < time_zero_costs.min()  # clairvoyant < Bellman < commitment


def test_replay_deadline_ties_and_prefix_nonanticipation():
    n = 12
    now = np.full(n, 100)
    wait = np.full((n, 4), 99.0)
    pred = dict(
        immediate_wei=now, wait_wei=wait, rolling_wei=now, committed_wei=np.full((n, 5), 100)
    )
    before = kernels.replay_predictions(pred, np.arange(8))
    assert np.all(before["bellman"][0] == 5)
    assert np.all(before["rolling"][0] == 1) and np.all(before["one_shot"][0] == 1)
    wait[1, 2] = now[1]
    assert kernels.replay_predictions(pred, [0])["bellman"][0].item() == 2
    wait[2:] = 9999  # no later closure can affect a decision already made
    assert kernels.replay_predictions(pred, [0])["bellman"][0].item() == 2
    with pytest.raises(ValueError):
        kernels.replay_predictions(pred, [8])


@pytest.mark.parametrize(
    "fit",
    [
        FullnessFit(-0.15, -0.045, 0.037, 0.66, 1.5, 0.0004, 0),
        BetaFit((0.5, -2.2), (0.23, 1.13), (0.29, 0.08, 0.16), (0.1, 0.26, 0.21), 0.0004, 0),
    ],
)
def test_parent_updates_quadrature_and_grid(fit):
    limit, base = 60_000_001, 100_000_000
    parent = parents([0, 30_000_000, 48_000_000, limit], limit, base)
    coarse = kernels.solve_grid(fit, [1e7, 1e9], resolution=64).predict(parent)
    fine = kernels.solve_grid(fit, [1e7, 1e9], resolution=128).predict(parent)
    immediate = [87_500_000, 100_000_000, 107_500_000, 112_500_000]
    np.testing.assert_array_equal(fine["immediate_wei"], immediate)
    for k in (2, 5):
        exact = [
            kernels.tree_wait_ratio(fit, base, gas, limit, k, nodes=20) for gas in parent.gas_used
        ]
        refined = fine["wait_wei"][:, k - 2] / immediate
        assert np.max(np.abs(refined - exact)) < 0.0005
        assert np.max(np.abs(refined - coarse["wait_wei"][:, k - 2] / immediate)) < 0.0005
    with pytest.raises(ValueError, match="griglia"):
        kernels.solve_grid(fit, [1e6, 1e7]).predict(parents([1], base=10**14))


def test_exact_fee_can_exceed_int64_intermediate_product():
    base, limit = 10**13, 60_000_001
    gas = np.array([0, limit // 2, limit])
    expected = [base - base // 8, base, base + base * (limit - limit // 2) // (limit // 2) // 8]
    np.testing.assert_array_equal(kernels._checked_fee(np.array([base]), gas, limit), expected)
