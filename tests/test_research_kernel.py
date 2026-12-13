import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.distributional_bellman import research_kernel as rk
from experiments.math_exp.control_exp.distributional_bellman import sequential


def sample(n=4100):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, 8))
    limit = rng.integers(100000, 110000, n)
    blocks = pd.DataFrame(
        dict(
            block_number=np.arange(n),
            gas_used=rng.integers(0, limit + 1),
            gas_limit=limit,
            base_fee_per_gas=rng.integers(10**7, 10**9, n),
        )
    )
    return blocks, x


def test_exact_legacy_control_and_nonanticipation():
    blocks, x = sample()
    rows = np.arange(4000)
    model = rk.fit_model(blocks, rows, x[:4001], dict(n1=4, n2=2, price_quantiles=[]))
    old = sequential.fit_kernel(blocks, rows, x[:4001], 4, 2)
    kernel = model["kernels"][0]
    for key in ("used", "limit", "prob", "counts"):
        np.testing.assert_array_equal(kernel[key], old[key])
    new = rk.replay_model(blocks, rows, x[:4003], model)
    prior, _ = sequential.replay(blocks, rows, x[:4003], old)
    for key in prior:
        np.testing.assert_array_equal(new[key], prior[key])
    # Mutating all observations after the first closed parent cannot change its initial choice.
    other = blocks.iloc[:4].copy()
    other.loc[1:, "gas_used"] = 0
    alt_x = x[:4].copy()
    alt_x[1:] = 100
    alt = rk.replay_model(other, rows[:1], alt_x, model)
    assert new.root_margin_wei[0] == alt.root_margin_wei[0]
    assert (new.offset[0] == 1) == (alt.offset[0] == 1)


def test_header_quadrature_reproduces_conditional_transition_factor():
    blocks, x = sample()
    rows = np.arange(4000)
    model = rk.fit_model(
        blocks,
        rows,
        x[:4001],
        dict(n1=2, n2=2, gas_bins=3, price_quantiles=[], gas_partition="joint_mean"),
    )
    k = model["kernels"][0]
    state = rk.encode(x[:4001], k["partition"])
    lim = blocks.gas_limit.to_numpy()[rows + 1]
    actual = 1 + (blocks.gas_used.to_numpy()[rows + 1] - lim // 2) / (8 * (lim // 2))
    factor = 1 + (k["used"] - k["limit"] // 2) / (8 * (k["limit"] // 2))
    conditional = np.einsum("imj,m->ij", k["prob"], factor)
    for i in range(len(k["prob"])):
        for j in range(len(k["prob"])):
            match = (state[:-1] == i) & (state[1:] == j)
            assert conditional[i, j] == pytest.approx(actual[match].sum() / (state[:-1] == i).sum())
    assert k["support"]["header_mae_factor"] < 1e-14


@pytest.mark.parametrize(
    "cfg",
    [
        dict(smooth=100),
        dict(price_pool=100),
        dict(partition="cluster", soft=True),
        dict(gas_partition="quantile", third="slope", n3=2),
    ],
)
def test_joint_laws_are_finite_and_normalized(cfg):
    blocks, x = sample(300)
    x[:, 2] = 0  # ties during adaptive subdivision
    rows = np.arange(290)
    model = rk.fit_model(blocks, rows, x[:291], dict(n1=2, n2=2, gas_bins=4, **cfg))
    for k in model["kernels"]:
        assert np.all(k["prob"] >= 0)
        np.testing.assert_allclose(k["prob"].sum(axis=(1, 2)), 1)
        assert np.all(k["counts"] > 0)
    assert rk.support_summary(model).n_train.sum() == len(rows)
    assert rk.replay_model(blocks, rows, x[:293], model).offset.between(1, 5).all()


def test_integer_tie_and_deadline_in_single_state():
    blocks, x = sample(10)
    rows = np.arange(6)
    blocks["base_fee_per_gas"] = 80
    blocks["gas_limit"] = 2
    for gas, offset in [(1, 1), (0, 5), (2, 1)]:
        blocks["gas_used"] = gas
        model = rk.fit_model(blocks, rows, x[:7], dict(n1=1, n2=1, price_quantiles=[]))
        frame = rk.replay_model(blocks, rows, x[:9], model)
        assert np.all(frame.offset == offset)
        if gas == 1:
            assert np.all(frame.integer_fallbacks == 1)
            np.testing.assert_array_equal(frame.expected_wei, 80)


def test_invalid_nonadjacent_samples():
    blocks, x = sample(8)
    with pytest.raises(ValueError, match="cohort"):
        rk.fit_model(blocks, np.array([0, 2]), x[:3])
