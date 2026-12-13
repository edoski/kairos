"""Cronologia, costi in wei e due obiettivi nella scelta del blocco."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from experiments.math_exp.control_exp.paper_timing_policy import (
    FullnessFit,
    _paths,
    fit_timing_policies,
    predict_timing_policy,
)
from kairos.temporal import _forming_child_base_fee


def _blocks(n=40):
    rows = []
    rng = np.random.default_rng(16)
    base = 100_000_000
    for i in range(n):
        gas_limit = 10_001
        used = rng.integers(gas_limit + 1)
        rows.append((i, used, gas_limit, base))
        base = _forming_child_base_fee(base, int(used), gas_limit)
    return pd.DataFrame(rows, columns=["block_number", "gas_used", "gas_limit", "base_fee_per_gas"])


def test_same_paths_different_decisions_for_hit_and_cost():
    parent = _blocks(1)
    fit = FullnessFit(0, 0, 0, 1, 5, 0, 0)
    # P(fee2 < fee1) = 2/3; due risparmi piccoli e una perdita grande.
    shocks = np.repeat(logit([0.49, 0.49, 0.99])[:, None], 4, axis=1)
    hit, fee = _paths(parent, fit, shocks)
    assert hit[0, 0] == 2 and fee[0, 0] == 1
    # In parità in wei l'oracolo e i due obiettivi scelgono il primo minimo.
    parent["gas_limit"] = 10000
    hit, fee = _paths(parent, fit, np.zeros((3, 4)))
    assert np.all(hit == 1) and np.all(fee == 1)


def test_single_path_updates_known_fee_and_previous_fullness_in_order():
    parent = _blocks(1)
    fit = FullnessFit(0.1, 0.6, 0.4, 1, 6, 0.01, 0.02)
    shocks = np.array([[-np.inf, 2.0, np.inf, -0.5], [0.0, -0.4, 0.1, 0.5]])
    hit, fee = _paths(parent, fit, shocks)
    trajectories = []
    for path in shocks:
        previous, used, limit = parent.loc[0, ["base_fee_per_gas", "gas_used", "gas_limit"]].map(
            int
        )
        prices = [_forming_child_base_fee(previous, used, limit)]
        for shock in path:
            share = used / limit
            share = 1e-6 if share == 0 else 1 - 1e-6 if share == 1 else share
            location = 0.1 + 0.6 * logit(share) + 0.4 * np.log(previous / 1e9)
            used = int(np.rint(expit(location + shock) * limit))
            previous = prices[-1]
            prices.append(_forming_child_base_fee(previous, used, limit))
        trajectories.append(prices)
    for k in range(2, 6):
        paths = np.array(trajectories)[:, :k]
        assert hit[0, k - 2] == 1 + np.argmax(np.bincount(paths.argmin(axis=1)))
        assert fee[0, k - 2] == 1 + paths.mean(axis=0).argmin()


def test_training_ignores_future_and_forecast_only_reads_closed_parent():
    blocks = _blocks(301)
    train = np.arange(10, 180)
    fits = fit_timing_policies(blocks, train)
    changed = blocks.copy()
    changed.loc[181:, "gas_used"] = 0
    assert fits == fit_timing_policies(changed, train)
    assert fits["unconditional"].fullness_slope == fits["unconditional"].base_slope == 0
    fit = fits["conditional"]
    orig = np.arange(210, 220)
    before = predict_timing_policy(blocks, orig, "conditional", fit, 32)
    blocks.loc[220:, ["gas_used", "base_fee_per_gas"]] = 1
    pd.testing.assert_frame_equal(
        before, predict_timing_policy(blocks, orig, "conditional", fit, 32)
    )
    with pytest.raises(ValueError, match="potenza"):
        predict_timing_policy(blocks, orig, "conditional", fit, 30)
