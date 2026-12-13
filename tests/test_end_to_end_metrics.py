import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.end_to_end import metrics


def paired_outcomes():
    rows = []
    for origin in range(2):
        for p, submit, mass, base, tip, penalty in [
            ("rolling_p50", 1, [1, 0, 0, 0, 0], 2.0, 0.5, 0.0),
            ("control", 4, [0, 0, 0, 0.5, 0.25], 1.5, 0.75, 0.25 * 4),
        ]:
            if origin == 1 and p == "control":
                submit, mass, base, tip, penalty = np.nan, np.zeros(5), 0.0, 0.0, 4.0
            rows.append(
                dict(
                    origin=origin,
                    policy=p,
                    day=f"2026-07-{20 + origin}",
                    cutoff_ms=1784505600000 + origin * 86400000,
                    submit_step=submit,
                    **dict(zip(metrics.INCLUSION, mass, strict=True)),
                    base_paid=base,
                    priority_paid=tip,
                    penalty=penalty,
                    regime_base=str(origin),
                )
            )
    return pd.DataFrame(rows)


def test_weights_cost_denominators_times_deltas_and_uncertainty():
    f = metrics.episode_means(paired_outcomes(), "rolling_p50")
    scores, timing = metrics._summaries(f)
    c = scores.set_index("policy").loc["control"]
    assert c.included == 0.375 and c.pending == 0.125 and c.never_submitted == 0.5
    assert c.paid == 1.125 and c.paid_gwei_per_gas_included == 3.0
    assert c.paid_eth_per_tx_included == 3 * 21_000 / 1e9
    assert c.objective == 3.625 and c.submit_median_step == 4 and c.include_median_step == 4
    assert c.include_mean_step == pytest.approx((4 * 2 + 5) / 3)
    assert (
        timing.query("policy == 'control' and event == 'include'").fraction_all_origins.sum()
        == 0.375
    )
    refs = ["rolling_p50"]
    contrasts = metrics._differences(f, refs)
    assert np.isclose(contrasts["contributions"].objective_contribution.sum(), 1.125)
    levels, paired = metrics._uncertainty(f, refs, 256, 2026)
    d = paired.query("block == 'utc_day' and metric == 'objective'").iloc[0]
    assert (d.lower, d.estimate, d.upper) == (0.75, 1.125, 1.5)
    assert d.clusters == 2 and levels["block"].nunique() == 3


def test_repeated_draws_do_not_inflate_episode_count():
    f = paired_outcomes()
    doubled = pd.concat([f.assign(draw=0), f.assign(draw=1)])
    pd.testing.assert_frame_equal(
        metrics.episode_means(doubled, "rolling_p50"), metrics.episode_means(f, "rolling_p50")
    )
    with pytest.raises(ValueError, match="same origins"):
        metrics.episode_means(doubled.iloc[:-1], "rolling_p50")


def test_rejects_future_submit_and_no_fee_on_failure():
    f = paired_outcomes()
    f.loc[0, "submit_step"] = 2
    with pytest.raises(ValueError, match="before submit"):
        metrics.episode_means(f, "rolling_p50")
    f = paired_outcomes()
    f.loc[3, "priority_paid"] = 1
    with pytest.raises(ValueError, match="failed transaction"):
        metrics.episode_means(f, "rolling_p50")


def test_mc_diagnostics_use_paired_draws_and_one_terminal_payment(tmp_path):
    full = paired_outcomes()
    path = tmp_path / "exact.parquet"
    full.to_parquet(path, index=False)
    mc = []
    for _, row in full.iterrows():
        for draw in range(4):
            base, tip, penalty, step = 0.0, 0.0, 4.0, np.nan
            if row.policy == "rolling_p50":
                base, tip, penalty, step = 2.0, 0.5, 0.0, 1
            elif row.origin == 0 and draw < 3:
                base, tip, penalty, step = 2.0, 1.0, 0.0, (4 if draw < 2 else 5)
            mc.append(
                dict(
                    origin=row.origin,
                    draw=draw,
                    policy=row.policy,
                    base_paid=base,
                    priority_paid=tip,
                    penalty=penalty,
                    include_step=step,
                )
            )
    sample = tmp_path / "crn.parquet"
    pd.DataFrame(mc).to_parquet(sample, index=False)
    diag, events = metrics.audit_crn(path, sample, tmp_path)
    assert np.allclose(diag.error, 0)
    assert diag.origins.eq(2).all() and diag.draws.eq(4).all()
    assert np.isclose(events.query("policy == 'control'").contribution.sum(), 1.125)
