import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp import stopping_metrics
from experiments.math_exp.control_exp.paper_timing_metrics import paired_intervals, timing_metrics


def test_paired_temporal_costs_and_first_ties(tmp_path, monkeypatch):
    n = 30
    blocks = pd.DataFrame(
        {
            "gas_used": np.arange(n) % 7,
            "gas_limit": 8,
            "timestamp": np.arange(n) * 21600,
            "base_fee_per_gas": np.resize([100, 100, 130, 120, 110, 90, 90], n),
        }
    )
    starts = np.array([7, 8, 11, 12, 14, 17, 18, 19, 20, 21, 22])
    monkeypatch.setattr(stopping_metrics, "paper_origins", lambda _blocks, role: np.arange(7))
    fees = blocks.base_fee_per_gas.to_numpy()[starts[:, None] + np.arange(1, 6)]
    candidate = np.resize([5, 1, 3], len(starts))
    reference = np.ones(len(starts), dtype=int)
    key = ("alpha", "bellman")
    actions = {key: candidate, ("alpha", "rolling"): reference, ("kairos", "rolling"): reference}
    expected = {key: np.full(len(starts), 100)}
    tables = stopping_metrics.write_metrics(
        tmp_path, blocks, starts, "synthetic", actions, expected
    )
    scores = tables["scores"].set_index(["law", "policy"])
    original = timing_metrics(fees, candidate)
    actual = fees[np.arange(len(starts)), candidate - 1]
    for metric in (
        "accuracy_pct",
        "savings_pct",
        "over_optimum_pct",
        "mean_offset",
        "selected_gwei",
    ):
        assert scores.loc[key, metric] == pytest.approx(original[metric])
    assert scores.loc[key, "regret_wei"] == pytest.approx((actual - fees.min(axis=1)).mean())
    assert scores.loc[key, "expected_wei"] == 100
    assert scores.loc[("reference", "oracle"), "accuracy_pct"] == 100
    assert scores.loc[("reference", "immediate"), "savings_pct"] == 0
    assert scores.loc[("kairos", "rolling"), "expected_n"] == 0
    assert pd.isna(scores.loc[("kairos", "rolling"), "expected_wei"])
    np.testing.assert_allclose(scores.filter(regex=r"^offset_\d_pct$").sum(axis=1), 100)
    for subset in ("daily", "regimes"):
        assert (tables[subset].groupby(["law", "policy"]).n.sum() == len(starts)).all()
    paired = tables["paired"].query("policy == 'bellman' and reference_law == 'alpha'")
    delta_cost = paired[paired.metric == "selected_wei"]
    np.testing.assert_allclose(delta_cost.delta, (actual - fees[:, 0]).mean())
    assert set(delta_cost.cluster) == {"day", "3day_circular"}
    archived = paired_intervals(fees, candidate, reference, starts // 4, resamples=5000)
    savings = paired.query("metric == 'savings_pct' and cluster == 'day'").iloc[0]
    np.testing.assert_allclose(
        savings[["delta", "lower", "upper"]].to_numpy(dtype=float),
        archived.set_index("metric").loc["savings_pct"],
    )
    prices = tables["price_contributions"].query("law == 'alpha' and reference_law == 'alpha'")
    assert prices.n.sum() == len(starts)
    assert prices.contribution_selected_wei.sum() == pytest.approx((actual - fees[:, 0]).mean())
    assert prices.contribution_savings_pp.sum() == pytest.approx(savings.delta)
    assert len(list(tmp_path.glob("*_synthetic.csv"))) == 5
