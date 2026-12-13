from itertools import product

import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.full_control import replay


def test_joint_common_inclusions_against_all_uniform_histories():
    fees = [1, 5, 2, 4, 3]
    data = []
    for p, q in [
        ([0, 0.75, 0.25, 0, 0.5], [-1, 2, 2, 3, 5]),
        ([0.5, 0.25, 0.75, 0, 0.25], [1, 2, 3, 4, 5]),
    ]:
        frame = pd.DataFrame({"origin": [7]})
        for i in range(5):
            frame[f"p_{i + 1}"] = p[i]
            frame[f"q_{i + 1}"] = q[i]
            frame[f"base_wei_{i + 1}"] = fees[i]
        data.append((frame, p, q))
    expected = np.zeros(3)
    for cell in product([0.125, 0.375, 0.625, 0.875], repeat=5):
        amounts = []
        for _, p, q in data:
            hit = next((i for i in range(5) if cell[i] < p[i]), None)
            if hit is not None:
                amounts.append((fees[hit] + q[hit]) / 1e9)
        if len(amounts) == 2:
            expected += [1, *amounts]
    result = replay.common_inclusions(data[0][0], data[1][0]).iloc[0]
    np.testing.assert_allclose(
        result[["both_included", "left_paid_both", "right_paid_both"]], expected / 4**5, atol=1e-18
    )


def test_quote_uses_reached_closed_parent_and_persists_after_submit(monkeypatch):
    # The K=5 head waits once; the remaining heads all stay on the new parent.
    heads = pd.DataFrame(
        {
            "parent_block": np.arange(10, 16),
            "action_k5": 4,
            "action_k4": 0,
            "action_k3": 0,
            "action_k2": 0,
        }
    )
    archive = pd.DataFrame(
        {
            "origin": [10, 11],
            "submit_parent": [11, 12],
            "submit_step": [2, 2],
            "tip_p50_wei": [19, 20],
        }
    )
    monkeypatch.setattr(
        pd, "read_parquet", lambda f: heads if f.name.startswith("kairos_") else archive
    )
    blocks = pd.DataFrame(
        {
            "all_tx_gas_weighted_p50_wei": [3, 9, 55, 17],
            "p50_source_height": [9, 9, 10, 9],
            "p50_wei": [18, 19, 20, 21],
        },
        index=[10, 11, 12, 13],
    )
    plans = replay.baseline_plans(np.array([10, 11]), blocks, 45.9)
    np.testing.assert_array_equal(plans["rolling_p50"], [[-1, 9, 9, 9, 9], [-1, 45, 45, 45, 45]])
    np.testing.assert_array_equal(plans["rolling_legacy_p50"][:, 1], [19, 20])
    blocks.loc[11, "p50_source_height"] = 12
    with pytest.raises(ValueError, match="closed-parent audit"):
        replay.baseline_plans(np.array([10, 11]), blocks, 45.9)


def test_only_first_inclusion_is_paid_at_child_and_failure_costs_M():
    class Environment:
        first = 100
        time = np.arange(8) * 12_000 + 1_000

        def hazards(self, origins, plan, age_reset=False):
            assert not age_reset and len(origins) == 2
            p = np.array([[0, 0.5, 0.5, 0, 0], [0, 0, 0, 0, 0]])
            return p, plan >= 0

    fees = np.array([4, 7, 9, 11, 13, 12, 8, 6])
    blocks = pd.DataFrame(
        {"base_wei": fees, "next_base_wei": np.roll(fees, -1)}, index=range(100, 108)
    )
    origins = np.array([100, 101])
    common = pd.DataFrame(
        {
            "day": ["a", "a"],
            "cutoff_ms": [1000, 13_000],
            "regime_fullness": "T1",
            "regime_base": "T2",
        },
        index=origins,
    )
    plan = np.array([[-1, 2, 5, 5, 5], [-1] * 5])
    a, b = replay.score(Environment(), origins, common, blocks, plan, 50.5, "test").to_dict(
        "records"
    )
    assert a["submit_step"] == 2 and a["replacement_mass"] == 0.5
    assert a["inclusion"] == 0.75 and a["pending"] == 0.25
    assert a["base_paid"] == (0.5 * 9 + 0.25 * 11) / 1e9
    assert a["priority_paid"] == (0.5 * 2 + 0.25 * 5) / 1e9
    assert a["penalty"] == 0.25 * 50.5 / 1e9
    assert b["no_submit"] == 1 and b["paid"] == 0 and b["penalty"] == 50.5 / 1e9
