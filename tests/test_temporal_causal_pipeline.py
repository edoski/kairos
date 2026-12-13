"""Perturb raw future blocks after fitting both the temporal law and transition kernel."""

import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.paper_ml_features import future_fullness
from experiments.math_exp.control_exp.temporal_bellman import data, encoders, kernel


def dynamic_headers(gas):
    target = 15_000_000
    base = [1_000_000_000]
    for g in gas[:-1]:
        b = base[-1]
        magnitude = b * abs(int(g) - target) // target // 8
        delta = max(1, magnitude) if g > target else -magnitude
        base.append(b + delta)
    n = len(gas)
    return pd.DataFrame(
        dict(
            block_number=np.arange(n),
            timestamp=1700000000 + np.arange(n) * 12,
            gas_limit=2 * target,
            gas_used=gas,
            tx_count=gas // 21000,
            effective_priority_fee_per_gas_p50=10 + gas // 100000,
            effective_priority_fee_per_gas_p90=20 + gas // 100000,
            base_fee_per_gas=base,
        )
    )


@pytest.mark.parametrize("arch", ["tcn", "gru"])
def test_raw_suffix_through_frozen_law_and_bellman(tmp_path, arch):
    rng = np.random.default_rng(77)
    gas = rng.integers(8_000_000, 22_000_001, 1024)
    blocks = dynamic_headers(gas)
    observed = 945
    alternate_gas = gas.copy()
    alternate_gas[observed + 1 :] = 28_000_000
    other = dynamic_headers(alternate_gas)
    pd.testing.assert_frame_equal(blocks.iloc[: observed + 1], other.iloc[: observed + 1])

    training = np.arange(100, 612)
    y = future_fullness(blocks, training)
    # Six-bit synthetic clusters partition the training trajectories by their step-one fullness.
    labels = np.argsort(np.argsort(y[:, 0], kind="stable"), kind="stable") // 8
    means = np.stack([y[labels == k].mean(axis=0) for k in range(64)])
    v = encoders.donor_variograms(y, labels)
    checkpoint = tmp_path / "encoder.pt"
    x = data.network_inputs(blocks)
    encoders.fit_encoder(
        *x,
        training,
        y,
        labels,
        v,
        checkpoint,
        arch=arch,
        loss="joint",
        epochs=1,
        batch=128,
        device="cpu",
    )
    train_parents = np.arange(training[0], training[-1] + 2)
    tx = kernel.signals(
        encoders.predict_encoder(*x, train_parents, checkpoint, device="cpu"), means
    )
    fit = kernel.fit(blocks, training, tx, n1=32)
    origins = np.arange(observed - 8, observed + 1)
    parents = np.arange(origins[0], origins[-1] + 4)

    def policy(frame, inputs):
        p = encoders.predict_encoder(*inputs, parents, checkpoint, device="cpu")
        signal = kernel.signals(p, means)
        actions, q = kernel.replay(frame, origins, signal, fit)
        return p, signal, actions, q

    p, signal, actions, q = policy(blocks, x)
    perturbed, new_signal, after, altered_q = policy(other, data.network_inputs(other))
    prefix = parents <= observed
    np.testing.assert_array_equal(p[prefix], perturbed[prefix])
    assert np.abs(p[~prefix] - perturbed[~prefix]).max() > 0
    np.testing.assert_array_equal(signal[prefix], new_signal[prefix])
    for step in range(4):
        reached = origins + step <= observed
        np.testing.assert_array_equal(q[reached, step], altered_q[reached, step])
        # Every stop/wait predicate determined by the shared prefix remains identical.
        np.testing.assert_array_equal(
            actions.offset[reached] == step + 1, after.offset[reached] == step + 1
        )
    assert actions.offset.between(1, 5).all() and after.offset.between(1, 5).all()
    # With a one-state declining transition all episodes must take their fifth, and last, price.
    falling = dict(
        price_cuts=[],
        kernels=[
            dict(
                prob=np.ones((1, 1, 1)),
                used=np.array([0]),
                limit=np.array([2]),
                cuts1=np.array([]),
                cuts2=np.empty((1, 0)),
            )
        ],
    )
    for frame, signals in ((blocks, signal), (other, new_signal)):
        result, _ = kernel.replay(frame, origins, signals, falling)
        assert np.all(result.offset.to_numpy() == 5)
