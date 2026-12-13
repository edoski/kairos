"""Audit July accounts from archived first-hit masses. No rescoring or policy selection."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..version_validation.manifest import DATA, verify_version_payments
from ..version_validation.reference import ARMS, DAYS, array
from ..version_validation.scenario_metrics import FIELDS, METRICS

REPLAY = DATA / "version_validation/replay/test"
ORIGINS = DATA / "full_control/test/origins.parquet"
MATCH = DATA / "full_control/validation/matching.json"
CONFIG = DATA / "mempool_pilot/2026-07-19/phase7_5/configuration.json"
MASSES = REPLAY / "version_masses.parquet"
INPUTS = (
    ORIGINS,
    MATCH,
    CONFIG,
    MASSES,
    DATA / "end_to_end/cohort/blocks.parquet",
    REPLAY / "metrics.csv",
    REPLAY / "tipping.csv",
    REPLAY / "paired.csv",
)
LAWS = ("instant", "race", "delay_1", "first_only", "interrupted")
Q = [f"q_{j}" for j in range(1, 6)]


def _check_versions(arms, original):
    """Check which publication can win, conditional on survival in each scenario."""
    for frame in arms.values():
        pd.testing.assert_frame_equal(
            frame[["day", "cutoff_ms", *Q]], original[["day", "cutoff_ms", *Q]]
        )
        if array(frame, "empirical").any() or not (array(frame, "reach") > 0).all():
            raise ValueError("Expected purely simulated rows with positive reach")
    bids = array(original, "q")
    published = np.diff(bids, axis=1, prepend=-1) > 0
    if (np.diff(bids, axis=1) < 0).any():
        raise ValueError("Offer withdrawn or reduced")
    first = published & (published.cumsum(axis=1) == 1)
    for j in range(1, 6):
        cols = [f"inc_slot{j}_version{v}" for v in range(1, j + 1)]
        conditional = {
            s: f[cols].to_numpy() / f[[f"reach_{j}"]].to_numpy() for s, f in arms.items()
        }
        live, initial = published[:, :j], first[:, :j]
        delayed = live.copy()
        delayed[:, -1] = initial[:, -1]
        for scenario, allowed in (("instant", live), ("delay_1", delayed)):
            latest = allowed & (allowed[:, ::-1].cumsum(axis=1)[:, ::-1] == 1)
            if conditional[scenario][~latest].any():
                raise ValueError(f"{scenario}: winner outside latest available version")
        race = conditional["race"]
        if race[~live].any():
            raise ValueError("A hold or wait created a winner")
        # On this frozen tape the hazard is monotone across offered versions.
        # The old cumulative hazard is observable under the delayed law.
        expectations = [
            (race * initial, conditional["first_only"]),
            (race[:, :-1].sum(axis=1), conditional["delay_1"][:, :-1].sum(axis=1)),
            (race.sum(axis=1), conditional["instant"].sum(axis=1)),
            (race.sum(axis=1), original[f"p_{j}"]),
            (race * (live.sum(axis=1, keepdims=True) == 1), conditional["interrupted"]),
        ]
        for actual, expected in expectations:
            np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        arms["instant"][["paid", "inclusion", "penalty", "objective"]],
        original[["paid", "inclusion", "penalty", "objective"]],
        atol=1e-12,
        rtol=0,
    )


def _race_causes(frame):
    """First-hit masses on raises only. 'Other' is an earlier publication of this policy."""
    rows = []
    bids = array(frame, "q")
    for j in range(2, 6):
        prior = bids[:, : j - 1]
        previous = prior[:, -1]
        raised = (previous >= 0) & (bids[:, j - 1] > previous)
        mass = frame[[f"inc_slot{j}_version{v}" for v in range(1, j + 1)]].to_numpy()
        latest = prior == previous[:, None]  # held slots have zero publication mass
        old = (mass[:, :-1] * latest).sum(axis=1)
        other = (mass[:, :-1] * ~latest).sum(axis=1)
        reach = frame[f"reach_{j}"].to_numpy()
        none = reach - mass.sum(axis=1)
        if (none < -1e-14).any():
            raise ValueError("First-hit mass exceeds reach")
        rows.append(
            dict(
                slot=j,
                reached_mass=reach[raised].sum(),
                old=old[raised].sum(),
                new=mass[raised, -1].sum(),
                other=other[raised].sum(),
                none=none[raised].sum(),
                unknown=0.0,
            )
        )
    return pd.DataFrame(rows).set_index("slot")


def _metrics(means):
    """Inputs are unconditional means. Mix first, then divide by the included mass."""
    return pd.DataFrame(
        {
            key: means[num] if den is None else means[num] / means[den]
            for key, (num, den) in METRICS.items()
        }
    )


def _thresholds(means):
    start, end = [means.loc[s].loc[["base", "ramp_mix"]] for s in ("instant", "delay_1")]
    # Conditional waits are ratios of affine functions with positive denominators,
    # hence they stay between their endpoints for all intermediate exposures.
    waits = _metrics(pd.concat([start, end])).blocks_per_included
    if waits.max() - waits.min() >= 0.25:
        raise ValueError("Latency may bind before inclusion")
    tips = pd.read_csv(REPLAY / "tipping.csv")
    tips = tips.query("scenario == 'delay_1' and comparator == 'ramp_mix' and status == 'crossing'")
    rows = []
    for metric, target in [("inclusion", -0.001), ("objective", 0.0)]:
        a, b = [m.at["base", metric] - m.at["ramp_mix", metric] for m in (start, end)]
        exposure = (target - a) / (b - a)
        saved = tips[tips.metric.eq(metric) & tips.level.eq(target)].exposure.item()
        np.testing.assert_allclose(exposure, saved, atol=1e-12, rtol=0)
        levels = _metrics((1 - exposure) * start + exposure * end)
        delta = levels.loc["base"] - levels.loc["ramp_mix"]
        rows.append(dict(metric=metric, level=target, exposure=exposure, **delta))
    return pd.DataFrame(rows)


def _delay_costs(bellman, ramp):
    """Explain the cost difference with identical first-hit paths under one-block delay."""
    pd.testing.assert_frame_equal(
        bellman[["inclusion", "base_paid", "penalty", "mass_steps"]],
        ramp[["inclusion", "base_paid", "penalty", "mass_steps"]],
        check_exact=True,
    )
    rows = []
    for j in range(1, 6):
        columns = [f"inc_slot{j}_version{v}" for v in range(1, j + 1)]
        mass = bellman[columns].sum(axis=1)
        np.testing.assert_array_equal(mass, ramp[columns].sum(axis=1))
        tips = []
        for f in (bellman, ramp):
            winning = (f[columns].to_numpy() * f[Q[:j]].to_numpy()).sum(axis=1)
            bid = f[f"q_{max(1, j - 1)}"].unique().item()
            np.testing.assert_allclose(winning, mass * bid, atol=1e-8, rtol=0)
            tips.append(bid)
        rows.append(
            dict(
                slot=j,
                included_mass=mass.sum(),
                bellman_tip_wei=tips[0],
                ramp_tip_wei=tips[1],
                delta_wei_per_included=mass.sum() * (tips[0] - tips[1]) / bellman.inclusion.sum(),
            )
        )
    table = pd.DataFrame(rows)
    delta = (bellman.paid - ramp.paid).sum() * 1e9 / bellman.inclusion.sum()
    np.testing.assert_allclose(table.delta_wei_per_included.sum(), delta, atol=1e-7, rtol=0)
    return table


def run(out: Path) -> dict:
    audit = verify_version_payments()
    config = json.loads(CONFIG.read_text())
    m = config["penalties_wei"]["4"]
    [rule] = [
        r
        for r in json.loads(MATCH.read_text())
        if r["candidate"] == "base" and r["comparator"] == "rise_30_300m"
    ]
    weight = rule["weight"]
    if (rule["left"], rule["right"], weight) != (
        "rise_10_100m",
        "rise_30_300m",
        0.6533049112035156,
    ):
        raise ValueError("Validation mixture changed")
    panel = (
        pd.read_parquet(
            ORIGINS, filters=[("evaluator", "=", "history"), ("policy", "in", [*ARMS, "activity"])]
        )
        .set_index("origin")
        .sort_index()
    )
    if not panel.M_wei.eq(m).all() or audit["scenario_rows_checked"] != 328525:
        raise ValueError("Unexpected penalty or cohort")
    originals = dict(list(panel.groupby("policy")))
    base = originals["base"]
    sizes = {"all": len(base), **base.day.value_counts().to_dict()}
    if not base.index.is_unique or sizes != {"all": 13141, DAYS[0]: 6566, DAYS[1]: 6575}:
        raise ValueError("Unexpected July origins")
    # Compare decisions and economics only. The encoder states have distinct meanings.
    cols = ["day", "cutoff_ms", "submit_step", *Q, "paid", "inclusion", "penalty", "objective"]
    pd.testing.assert_frame_equal(base[cols], originals["activity"][cols], check_exact=True)

    accounts, causes, delayed = {}, {}, {}
    for policy in ARMS:
        reference = originals[policy]
        pd.testing.assert_frame_equal(base[["day", "cutoff_ms"]], reference[["day", "cutoff_ms"]])
        data = pd.read_parquet(MASSES, filters=[("policy", "=", policy)]).set_index("origin")
        arms = dict(list(data.sort_index().groupby("scenario")))
        if set(arms) != set(LAWS) or not np.isfinite(data[FIELDS]).all().all():
            raise ValueError("Incomplete scenario panel")
        _check_versions(arms, reference)
        causes[policy] = _race_causes(arms["race"])
        if policy in ("base", rule["left"]):
            delayed[policy] = arms["delay_1"]
        for scenario, f in arms.items():
            accounts[scenario, policy] = f[FIELDS].copy()
    b, r = delayed["base"], delayed[rule["left"]]
    _delay_costs(b, r).to_csv(out / "delay_10_100.csv", index=False)
    for scenario in LAWS:
        left, right = accounts[scenario, rule["left"]], accounts[scenario, rule["right"]]
        accounts[scenario, "ramp_mix"] = (1 - weight) * left + weight * right
    # Match the archived reduction order: column means for intersections,
    # contiguous rows in origin order for each period's published metrics.
    curves = pd.DataFrame({key: frame.mean() for key, frame in accounts.items()}).T.sort_index()
    sums = {}
    for (scenario, policy), frame in accounts.items():
        values = np.ascontiguousarray(frame)
        for period in sizes:
            part = values if period == "all" else values[base.day.eq(period)]
            sums[scenario, period, policy] = part.sum(axis=0)
    means = pd.DataFrame(sums, index=FIELDS).T.sort_index()
    keys = ["scenario", "period", "policy"]
    means.index.names = keys
    counts = means.index.get_level_values("period").map(sizes)
    means = means.div(counts, axis=0)
    scores = _metrics(means)
    saved = pd.read_csv(REPLAY / "metrics.csv").set_index(keys).sort_index()
    pd.testing.assert_index_equal(scores.index, saved.index)
    np.testing.assert_array_equal(saved.n, counts)
    np.testing.assert_allclose(scores, saved[list(METRICS)], rtol=0, atol=1e-12)
    delta = scores.xs("base", level="policy").reindex(scores.index.droplevel("policy"))
    delta.index = scores.index
    delta = delta - scores
    comparable = (delta.inclusion.abs() <= 0.001) & (delta.blocks_per_included.abs() <= 0.25)
    pairs = pd.read_csv(REPLAY / "paired.csv").rename(columns={"comparator": "policy"})
    paired = pairs.pivot(index=keys, columns="metric", values="delta")
    contrasts = delta.drop("base", level="policy")
    pd.testing.assert_index_equal(contrasts.index, paired.index)
    np.testing.assert_allclose(contrasts, paired[list(METRICS)], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(comparable.loc[pairs.set_index(keys).index], pairs.comparable)
    thresholds = _thresholds(curves)
    scores["n"] = counts
    scores["comparable"] = comparable
    scores.join(delta.add_prefix("bellman_minus_")).to_csv(out / "scenarios.csv")
    thresholds.to_csv(out / "thresholds.csv", index=False)
    causes["ramp_mix"] = (1 - weight) * causes[rule["left"]] + weight * causes[rule["right"]]
    race = pd.concat(causes, names=["policy", "slot"])
    hits = race.drop(columns="reached_mass")
    np.testing.assert_allclose(hits.sum(axis=1), race.reached_mass, atol=1e-12, rtol=1e-14)
    conditional = hits.div(race.reached_mass.where(race.reached_mass > 0), axis=0)
    race.join(conditional.add_prefix("p_")).to_csv(out / "race_causes.csv")
    return dict(
        **audit,
        origins=sizes,
        tcn_mlp_identical_decisions=len(base) * 5,
        mixture_weight_30_300=weight,
        m4_wei=m,
        paired_deltas=len(pairs),
        delayed_bellman_spends_more_origins=int((b.paid > r.paid).sum()),
        max_metric_residual=float((scores[list(METRICS)] - saved[list(METRICS)]).abs().max().max()),
        max_paired_residual=float((contrasts - paired).abs().max().max()),
        delay_exposure=thresholds.set_index("metric").exposure.to_dict(),
    )
