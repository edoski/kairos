"""Read-only cross-checks against frozen July archives and per-slot event ledgers."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SWEEP = Path(__file__).resolve().parents[1] / "penalty_frontier/results"
CONTROL = Path("outputs/control_exp")
FULL = CONTROL / "full_control/test"
VERSIONS = CONTROL / "version_validation/replay/test"
RENAME = {"base": "M4", "base_m3": "M3", "base_m5": "M5", "rolling_p50": "K100"}
KEY = ["scenario", "policy"]
METRICS = {
    "inclusion": "inclusion_pct",
    "inclusion_pp": "inclusion_pct",
    "paid_if_included": "cost_incl",
    "blocks_if_included": "wait_blocks",
    "paid": "spend_origin",
    "blocks_or_deadline": "censored_blocks",
    "cost_per_included": "cost_incl",
    "spend_per_origin": "spend_origin",
    "blocks_per_included": "wait_blocks",
}


def check(a, b):
    np.testing.assert_allclose(
        np.asarray(a, float), np.asarray(b, float), atol=2e-11, rtol=2e-13, equal_nan=True
    )


def archives(rows, pairs):
    old = pd.read_csv(SWEEP / "frontiera.csv").replace(RENAME)
    cols = list(old.columns[4:14]) + ["M_gwei"]
    current = rows.xs("totale", level="gruppo").loc[old.set_index(KEY).index]
    assert len(current) == 87 and old.unsupported_attempt_pct.count() == 71
    check(current[cols], old[cols])
    mask = old.unsupported_attempt_pct.notna().to_numpy()
    check(current.out_pct[mask], old.unsupported_attempt_pct[mask])

    v = pd.read_csv(VERSIONS / "metrics.csv").replace(RENAME)
    v = v[v.scenario.isin(["instant", "delay_1"])]
    assert len(v) == 36
    for r in v.itertuples():
        group = "totale" if r.period == "all" else r.period[-2:] + "/07"
        row = rows.loc[r.scenario, r.policy, group]
        check(
            [
                row.n,
                row.inclusion_pct / 100,
                row.cost_incl,
                row.spend_origin,
                row.wait_blocks,
                row.seconds,
                row.censored_blocks,
            ],
            [
                r.n,
                r.inclusion,
                r.cost_per_included,
                r.spend_per_origin,
                r.blocks_per_included,
                r.seconds_per_included,
                r.blocks_or_deadline,
            ],
        )

    scenarios = {"history": "instant", "original": "original"}
    f = pd.read_csv(FULL / "frontier.csv").replace(RENAME)
    found = 0
    for r in f.itertuples():
        key = (scenarios.get(r.evaluator), r.policy, "totale")
        if key in rows.index:
            row = rows.loc[key]
            check(
                [
                    row.inclusion_pct / 100,
                    row.wait_blocks,
                    row.cost_incl,
                    row.spend_origin,
                    row.base_incl,
                    row.tip_incl,
                    row.seconds,
                    row.out_pct / 100,
                ],
                [
                    r.inclusion,
                    r.mass_steps_if_included,
                    r.paid_if_included,
                    r.paid,
                    r.base_paid_if_included,
                    r.priority_paid_if_included,
                    r.mass_latency_sec_if_included,
                    r.unsupported_attempt_mass_fraction,
                ],
            )
            found += 1
    assert found == 12
    full = pd.read_csv(FULL / "paired.csv").replace(RENAME)
    full = full[(full.candidate == "M4") & full.evaluator.isin(scenarios)].copy()
    full["scenario"] = full.evaluator.map(scenarios)
    full.loc[full.kind == "matched", "comparator"] = "ramp_mix"
    versions = pd.read_csv(VERSIONS / "paired.csv").replace(RENAME)
    versions = versions[(versions.period == "all") & versions.scenario.isin(["instant", "delay_1"])]
    sweep = pd.read_csv(SWEEP / "appaiati.csv").replace(RENAME)
    for source, expected in [(full, 24), (versions, 50), (sweep, 280)]:
        matched = 0
        for r in source.itertuples():
            if r.metric not in METRICS:
                continue
            row = pairs.loc[(r.scenario, getattr(r, "policy", "M4"), r.comparator)]
            col = METRICS[r.metric]
            check(
                np.array([row[col], row[col + "_lo"], row[col + "_hi"]])
                / (100 if r.metric == "inclusion" else 1),
                [r.delta, r.lower, r.upper],
            )
            assert r.comparable == (row.status == "parita")
            matched += 1
        assert matched == expected, matched
    print("PASS 87 frozen points, 71 support rates, 36 version rows, 12 references, 354 paired CIs")


def events(dest, rows, ids):
    path = pd.read_parquet(SWEEP / "percorsi.parquet")
    np.testing.assert_array_equal(path[["origin", "day", "cutoff_ms"]], ids.iloc[:, :3])
    blocks = pd.read_parquet(CONTROL / "end_to_end/cohort/blocks.parquet").set_index(
        "parent_height"
    )
    submit = ids.submit_step.to_numpy()
    check(np.bincount(submit), [0, 3003, 2210, 2019, 2071, 3838])
    check(ids.parent, ids.origin + submit - 1)
    check(ids.raw_wei, blocks.loc[ids.parent, "all_tx_gas_weighted_p50_wei"])
    check(ids.base_submit_wei, blocks.loc[ids.parent, "next_base_wei"])
    slots = np.arange(1, 6)
    base = ids[[f"base_wei_{j}" for j in slots]].to_numpy()
    for j in slots:
        check(base[:, j - 1], blocks.loc[ids.origin + j - 1, "next_base_wei"])
    check(ids.band, 1 + np.searchsorted([40966708, 88980431, 189159886], base[:, 0]))
    groups = ["totale", "20/07", "21/07", "F1", "F2", "F3", "F4"]
    mask = np.array(
        [
            np.ones(len(ids)),
            ids.day.eq("2026-07-20"),
            ids.day.eq("2026-07-21"),
            *[ids.band.eq(i) for i in range(1, 5)],
        ],
        float,
    )
    rule = json.loads((SWEEP / "selection.json").read_text())["mix"]
    offers = pd.read_csv(dest / "offerte.csv").set_index("policy")
    ledger = pd.read_csv(dest / "scorporo_origini.csv.gz")
    check(ledger.origin, ids.origin)
    check(ledger.delta_totale, ledger.delta_base + ledger.delta_tip)
    check(ledger.delta_solo_base, ledger.b_tot - ledger.k_base)
    old = pd.read_csv(SWEEP / "inclusioni_comuni.csv").set_index(["policy", "comparator"])
    row = old.loc["M4", "rolling_p50"]
    joint = pd.read_csv(dest / "scorporo.csv").set_index("gruppo").loc[groups]
    check(joint.massa, mask @ ledger.massa.to_numpy())
    cols = [
        "b_tot",
        "k_tot",
        "k_base",
        "delta_base",
        "delta_tip",
        "delta_totale",
        "delta_solo_base",
    ]
    check(
        joint[cols],
        mask @ ledger[cols].mul(ledger.massa, axis=0).to_numpy() / joint.massa.to_numpy()[:, None],
    )
    check(
        joint.loc["totale", ["massa", "b_tot", "k_tot"]],
        [row.both_mass, row.cost_both, row.reference_both],
    )
    for (scenario, name), result in rows.groupby(level=KEY):
        folder = dest / "cache" / scenario
        if name.startswith("K") and scenario == "delay_1":
            folder = dest / "cache/instant"
        d = pd.read_parquet(folder / (name + ".parquet"))
        hits = d[[f"inc_{j}" for j in slots]].to_numpy()
        if name == "ramp_mix":
            low, high = [
                pd.read_parquet(folder / (rule[s] + ".parquet"), columns=list(d))
                for s in ("left", "right")
            ]
            check(d, low + (high - low) * rule["weight"])
        else:
            q, p, support = [
                d[[f"{prefix}_{j}" for j in slots]].to_numpy() for prefix in ("q", "p", "support")
            ]
            if name.startswith("K"):
                # Integer quotient/remainder, with exact ties to even.
                a, r = np.divmod(ids.raw_wei.to_numpy() * int(name[1:]), 100)
                raw = a + ((r > 50) | ((r == 50) & (a % 2 == 1)))
                bid = np.minimum(raw, 4580902140)
                check(q, np.where(slots >= submit[:, None], bid[:, None], -1))
                if scenario == "instant":
                    offer = offers.loc[name]
                    check(
                        [offer.zero, offer.clipped, offer["mean"], offer.inc],
                        [(bid == 0).sum(), (raw > bid).sum(), bid.mean() / 1e9, d.inclusion.mean()],
                    )
            else:
                plan = (
                    np.stack(path[name])
                    if name.startswith("M")
                    else np.tile(
                        np.rint(np.geomspace(*[int(x) * 1e6 for x in name[5:-1].split("_")], 5)),
                        (len(ids), 1),
                    )
                )
                if scenario == "delay_1":
                    # The first publication remains live. Only raises are shifted.
                    first = np.argmax(plan >= 0, axis=1)
                    index = np.maximum(slots - 2, first[:, None])
                    prior = np.take_along_axis(plan, index, axis=1)
                    plan = np.where(plan < 0, -1, prior)
                check(q, plan)
            assert ((p >= 0) & (p <= 1)).all() and (p[q < 0] == 0).all()
            survival = np.cumprod(1 - p, axis=1)
            check(hits, -np.diff(survival, prepend=1, axis=1))
            check(d.priority_paid, (hits * q).sum(1) / 1e9)
            attempted = (1 - hits.cumsum(1) + hits) * (q >= 0)
            check(d.attempt_mass, attempted.sum(1))
            check(d.unsupported_attempt_mass, (attempted * ~support).sum(1))
            check(d.no_submit, q[:, -1] < 0)
        check(d.inclusion, hits.sum(1))
        check(d.inclusion + d.no_submit + d.pending, np.ones(len(d)))
        check(d.base_paid, (hits * base).sum(1) / 1e9)
        check(d.paid, d.base_paid + d.priority_paid)
        check(d.mass_steps, hits @ slots)
        g = result.droplevel(KEY).loc[groups]
        mass = mask @ hits
        n = mask.sum(1)
        inc = mass.sum(1)
        check(g.n, n)
        check(g.included_mass, inc)
        check(g.inclusion_pct, 100 * inc / n)
        check(g.spend_origin, mask @ d.paid.to_numpy() / n)
        check(g.out_mass, mask @ d.unsupported_attempt_mass.to_numpy())
        check(g.attempts, mask @ d.attempt_mass.to_numpy())
        check(g.no_submit_pct, 100 * (mask @ d.no_submit.to_numpy()) / n)
        check(g.pending_pct, 100 * (mask @ d.pending.to_numpy()) / n)
        check(g.censored_blocks, (mass @ slots + 5 * (n - inc)) / n)
        check(g[[f"cum{i}_pct" for i in slots]], 100 * mass.cumsum(1) / n[:, None])
        with np.errstate(invalid="ignore"):
            check(g.out_pct, 100 * g.out_mass / g.attempts)
            check(g[[f"h{i}_pct" for i in slots]], 100 * mass / inc[:, None])
            check(
                g[
                    [
                        "base_incl",
                        "tip_incl",
                        "cost_incl",
                        "wait_blocks",
                        "seconds",
                        "seconds_submit",
                    ]
                ],
                mask
                @ d[
                    [
                        "base_paid",
                        "priority_paid",
                        "paid",
                        "mass_steps",
                        "mass_latency_sec",
                        "mass_submit_latency_sec",
                    ]
                ].to_numpy()
                / inc[:, None],
            )
    print("PASS event probabilities, delayed offers, K quotes, mixture and", len(rows), "strata")


def run(dest):
    totals = pd.read_csv(dest / "risultati.csv")
    strata = pd.read_csv(dest / "strati.csv")
    rows = pd.concat([totals, strata]).set_index([*KEY, "gruppo"]).sort_index()
    pairs = pd.read_csv(dest / "confronti.csv").set_index(["scenario", "left", "right"])
    assert rows.index.is_unique and pairs.index.is_unique
    assert len(totals) == 176 and len(rows) == 7 * 176 and len(pairs) == 1731
    archives(rows, pairs)
    events(dest, rows, pd.read_csv(dest / "origini.csv"))
    assert pairs.valid_draws.eq(5000).all()
    cols = list(dict.fromkeys(METRICS.values())) + ["base_incl", "tip_incl"]
    for group, frame in [
        ("totale", pairs.reset_index()),
        *pd.read_csv(dest / "delta_giorni.csv").groupby("day"),
    ]:
        table = rows.xs(group, level="gruppo")
        a, b = [
            table.loc[list(zip(frame.scenario, frame[key], strict=True)), cols].to_numpy()
            for key in ("left", "right")
        ]
        check(frame[cols], a - b)
    similar = pairs.inclusion_pct.abs() <= 0.10
    comparable = similar & (pairs.wait_blocks.abs() <= 0.25)
    check(pairs.status.eq("parita"), comparable)
    check(pairs.status.eq("solo_inclusione"), similar & ~comparable)
    check(pairs.status.eq("non_comparabile"), ~similar)
    for label, sign in [("sinistra", 1), ("destra", -1)]:
        dominates = (
            (sign * pairs.inclusion_pct >= -1e-10)
            & (sign * pairs.wait_blocks <= 1e-12)
            & (sign * pairs.cost_incl < -1e-12)
        )
        check(pairs.dominance.eq(label), dominates)
    print("PASS all paired contrasts, days and service classifications", len(pairs))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
