import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.distributional_bellman import research_kernel, sequential
from experiments.math_exp.control_exp.distributional_bellman.combination import immediate
from experiments.math_exp.control_exp.temporal_bellman import kernel


def test_two_signals_are_the_original_projections():
    p = np.array([[0.2, 0.8], [0.7, 0.3]])
    means = np.array([[0, 1, 0, 2], [2, 2, 2, 2]])
    np.testing.assert_allclose(kernel.signals(p, means), [[1.6, 1.8], [0.6, 1.3]])
    with pytest.raises(ValueError, match="weights"):
        kernel.signals(p * 2, means)


@pytest.mark.parametrize("n1", [32, 64])
def test_fitted_policy_exactly_reproduces_frozen_solver(n1):
    rng = np.random.default_rng(2026)
    n = 12000
    x = rng.random((n, 2))
    blocks = pd.DataFrame(
        dict(
            block_number=np.arange(n),
            gas_used=rng.integers(0, 32001, n),
            gas_limit=32000,
            base_fee_per_gas=rng.integers(10**7, 10**9, n),
        )
    )
    train, test = np.arange(10000), np.arange(10100, n - 5)
    model = kernel.fit(blocks, train, x[: len(train) + 1], n1)
    assert len(model["kernels"]) == 4
    assert sum(k["counts"].sum() for k in model["kernels"]) == len(train)
    bands = np.searchsorted(model["price_cuts"], immediate(blocks, train))
    for group, fitted in enumerate(model["kernels"]):
        np.testing.assert_allclose(fitted["prob"].sum(axis=(1, 2)), 1.0)
        original = sequential.fit_kernel(blocks, train, x[: len(train) + 1], n1, 4, bands == group)
        for field in ("prob", "used", "limit", "counts"):
            np.testing.assert_array_equal(fitted[field], original[field])
    xt = x[test[0] : test[-1] + 4]
    result, q = kernel.replay(blocks, test, xt, model)
    pd.testing.assert_frame_equal(result, research_kernel.replay_model(blocks, test, xt, model))
    assert q.shape == (len(test), 4)
    assert np.isfinite(q).all()
    assert result.offset.between(1, 5).all()
    with pytest.raises(ValueError, match="contiguous"):
        kernel.replay(blocks, test[::2], xt, model)


def test_observed_state_is_renewed_and_suffix_cannot_change_root():
    # State 0 emits a falling fee and persists in simulation. State 1 emits a rising fee.
    p = np.zeros((2, 2, 2))
    p[0, 0, 0] = p[1, 1, 1] = 1
    frozen = dict(
        price_cuts=[],
        kernels=[
            dict(
                prob=p,
                used=np.array([0, 2]),
                limit=np.array([2, 2]),
                cuts1=np.array([1.0]),
                cuts2=np.empty((2, 0)),
            )
        ],
    )
    blocks = pd.DataFrame(
        dict(block_number=np.arange(4), gas_limit=2, gas_used=1, base_fee_per_gas=80)
    )
    origin = np.array([0])
    x = np.zeros((4, 2))
    wait_to_deadline, q_before = kernel.replay(blocks, origin, x, frozen)
    assert wait_to_deadline.offset.item() == 5
    x[1:, 0] = 2
    blocks.loc[1:, "gas_used"] = 2
    new, q_after = kernel.replay(blocks, origin, x, frozen)
    assert q_after[0, 0] == q_before[0, 0]
    assert new.offset.item() == 2
    # The next opportunity costs 90 after its parent. Waiting there predicts a rise.
    assert q_after[0, 1] > 90


def test_heldout_kernel_forecast_and_coverage():
    from experiments.math_exp.control_exp.temporal_bellman.kernel_diagnostics import summarize

    rng = np.random.default_rng(42)
    n = 1400
    blocks = pd.DataFrame(
        dict(
            block_number=np.arange(n),
            gas_used=rng.integers(0, 10001, n),
            gas_limit=10000,
            base_fee_per_gas=rng.integers(10**7, 10**9, n),
        )
    )
    train, heldout = np.arange(1000), np.arange(1100, 1300)
    x = rng.random((n, 2))
    tx, vx = x[:1001], x[1100:1303]
    fit = research_kernel.fit_model(blocks, train, tx, {"n1": 2, "n2": 2})
    summary = summarize(blocks, train, heldout, tx, vx, fit)
    assert summary["kernel_coverage"].n.sum() == len(heldout)
    assert summary["kernel_coverage"].kernel_zero_mass.between(0, 1).all()
    assert summary["kernel_marginal"].groupby("horizon").n.sum().eq(len(heldout)).all()
    assert len(summary["kernel_dependence"]) == 4 * 3
