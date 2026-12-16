import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.transition_training.metrics import evaluate


def test_delay_keeps_old_tip_and_first_submit_then_pays_terminal_once(tmp_path):
    class Environment:
        first = 0
        time = np.arange(12) * 3_600_000

        def hazards(self, origins, plan, age_reset=False):
            assert not age_reset and len(origins) == 2
            return np.where(plan == 2, 1.0, np.where(plan == 1, 0.5, 0)), plan == 1

    origins = np.array([0, 6])
    common = pd.DataFrame(
        dict(
            day="1970-01-01",
            cutoff_ms=Environment.time[origins],
            regime_fullness="T1",
            regime_base="T1",
        ),
        index=origins,
    )
    fees = np.arange(12) + 10
    blocks = pd.DataFrame(
        dict(
            base_wei=fees, next_base_wei=np.roll(fees, -1), gas_used=np.where(fees == 12, 0, 35000)
        )
    )
    empirical = np.array([[-1, 1, 2, 2, 2], [-1] * 5])
    other = np.array([[-1, 1, 1, 1, 1], [1] * 5])
    plans = {"empirical": empirical, "economic": other, "predictive": empirical}
    evaluate(tmp_path, origins, common, blocks, plans, Environment(), 50, 37)
    rows = pd.read_parquet(tmp_path / "origins.parquet").query("policy == 'empirical'")
    instant, delay = (rows[rows.scenario == s] for s in ("instant", "delay_1"))
    np.testing.assert_allclose(instant.objective * 1e9, [0.5 * 13 + 0.5 * 15, 50])
    np.testing.assert_allclose(delay.objective * 1e9, [0.5 * 13 + 0.25 * 14 + 0.25 * 16, 50])
    np.testing.assert_array_equal(delay.q_3, [1, -1])
    np.testing.assert_array_equal(delay.requested_3, [2, -1])
    summary = pd.read_csv(tmp_path / "summary.csv").query("policy == 'empirical'")
    np.testing.assert_allclose(summary.unsupported_raise_mass, [0.25, 0.125])
    np.testing.assert_allclose(summary.wait_blocks, [2.5, 2.75])
    np.testing.assert_allclose(summary.wait_censored_blocks, [3.75, 3.875])
    paired = pd.read_csv(tmp_path / "paired.csv")
    row = paired.query(
        "scenario == 'instant' and policy == 'economic' and "
        "reference == 'predictive' and metric == 'inclusion_pct'"
    ).iloc[0]
    np.testing.assert_allclose([row.delta, row.lower, row.upper], [45.3125, -6.25, 96.875])
    assert not row.comparable

    groups = pd.read_csv(tmp_path / "paired_blocks.csv")
    pair = groups.query("scenario=='instant' and policy=='economic' and reference=='empirical'")
    assert pair.visible_paths_changed.sum() == 2 and pair.visible_slots_changed.sum() == 8
    guarded = pd.read_csv(tmp_path / "gas_sensitivity.csv")
    item = guarded.query("scenario=='instant' and policy=='empirical'").iloc[0]
    np.testing.assert_allclose(item.fee_included_gwei * 1e9, 15, rtol=0, atol=1e-12)
    support = pd.read_csv(tmp_path / "bid_support.csv")
    row = support.query("scenario=='instant' and policy=='empirical' and action=='raise'").iloc[0]
    assert row.outside_per_origin == 0.25
