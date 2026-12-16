"""Common-uniform intersection, event-weighted summaries and paired block intervals."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .sweep import BASE, COLUMNS, INC, PROB, SCENARIOS, SRC, K, Q, ex

METRICS = [
    "inclusion_pct",
    "wait_blocks",
    "cost_incl",
    "base_incl",
    "tip_incl",
    "spend_origin",
    "censored_blocks",
]
OTHERS = [f"K{i}" for i in K] + [n for n in ex.FIXED if n != ex.ROLL]


def groups(ids):
    return {
        "totale": np.ones(len(ids), bool),
        **{d[-2:] + "/07": (ids.day == d).to_numpy() for d in ids.day.unique()},
        **{f"F{i}": (ids.band == i).to_numpy() for i in range(1, 5)},
    }


def resample(ids, values):
    _, ix = np.unique(ids.cutoff_ms.to_numpy() // 10_800_000, return_inverse=True)
    n = ix.max() + 1
    draws = np.random.default_rng(20261212).multinomial(n, np.full(n, 1 / n), size=5000)
    return draws @ np.column_stack([np.bincount(ix, weights=v) for v in values.T])


def common(dest, ids):
    b, k = [pd.read_parquet(dest / (key + ".parquet")) for key in ("base", "rolling_p50")]
    joint = ex.replay.common_inclusions(b, k)
    # Integrate the pair of first hits explicitly. An earlier winner leaves the
    # other policy alone for subsequent slots. Identical uniforms within each slot.
    bp, kp = (d[PROB].to_numpy() for d in (b, k))
    pair = np.zeros((len(ids), 5, 5))
    live = np.ones(len(ids))
    for j in range(5):
        pair[:, j, j] = live * np.minimum(bp[:, j], kp[:, j])
        bfirst = live * np.maximum(bp[:, j] - kp[:, j], 0)
        kfirst = live * np.maximum(kp[:, j] - bp[:, j], 0)
        for t in range(j + 1, 5):
            pair[:, j, t], pair[:, t, j] = bfirst * kp[:, t], kfirst * bp[:, t]
            bfirst *= 1 - kp[:, t]
            kfirst *= 1 - bp[:, t]
        live *= 1 - np.maximum(bp[:, j], kp[:, j])
    mass = pair.sum((1, 2))
    np.testing.assert_allclose(mass, joint.both_included, atol=1e-14, rtol=0)
    assert (mass > 0).all()
    # Price the same event masses twice, without modifying bids, times or probabilities.
    amounts = {}
    detail = ids[["origin", "day", "band"]].assign(massa=mass)
    for d, name, hit, ref in [
        (b, "b", pair.sum(2), joint.left_paid_both),
        (k, "k", pair.sum(1), joint.right_paid_both),
    ]:
        assert (hit <= d[INC].to_numpy() + 1e-14).all()
        detail[[f"{name}_inc_{i}" for i in range(1, 6)]] = hit
        amounts[name + "_base"] = (hit * d[BASE].to_numpy()).sum(1) / 1e9
        amounts[name + "_tip"] = (hit * d[Q].to_numpy()).sum(1) / 1e9
        amounts[name + "_tot"] = amounts[name + "_base"] + amounts[name + "_tip"]
        np.testing.assert_allclose(amounts[name + "_tot"], ref, atol=1e-14, rtol=0)
    amounts["k_submit_base"] = mass * ids.base_submit_wei.to_numpy() / 1e9
    for part in ("base", "tip", "tot"):
        amounts["delta_" + ("totale" if part == "tot" else part)] = (
            amounts["b_" + part] - amounts["k_" + part]
        )
    amounts["delta_solo_base"] = amounts["b_tot"] - amounts["k_base"]
    np.testing.assert_allclose(
        amounts["delta_base"] + amounts["delta_tip"], amounts["delta_totale"], atol=1e-14
    )
    np.testing.assert_allclose(
        amounts["delta_totale"] + amounts["k_tip"], amounts["delta_solo_base"], atol=1e-14
    )
    matrix = np.column_stack([mass, *amounts.values()])
    detail[list(amounts)] = matrix[:, 1:] / mass[:, None]
    detail.to_csv(
        dest / "scorporo_origini.csv.gz",
        index=False,
        compression=dict(method="gzip", mtime=0, compresslevel=2),
    )
    rows = []
    for label, ix in groups(ids).items():
        sums = matrix[ix].sum(0)
        row = dict(
            gruppo=label,
            n=ix.sum(),
            massa=sums[0],
            copertura_pct=100 * sums[0] / ix.sum(),
            quota_k_pct=100 * sums[0] / k.inclusion[ix].sum(),
            quota_b_pct=100 * sums[0] / b.inclusion[ix].sum(),
        )
        boot = resample(ids[ix], matrix[ix])
        intervals = np.quantile(boot[:, 1:] / boot[:, [0]], [0.025, 0.975], axis=0)
        for i, col in enumerate(amounts):
            row[col], row[col + "_lo"], row[col + "_hi"] = sums[i + 1] / sums[0], *intervals[:, i]
        rows.append(row)
    pd.DataFrame(rows).to_csv(dest / "scorporo.csv", index=False)
    # Same P50 events, full P50 denominator.
    np.testing.assert_allclose(k.paid - k.priority_paid, k.base_paid, atol=1e-14)
    totals = (k[INC].to_numpy() * ids[BASE].to_numpy()).sum(1) / 1e9
    np.testing.assert_allclose(totals, k.paid - k.priority_paid, atol=1e-14)
    pd.DataFrame(
        dict(
            origin=k.origin,
            massa=k.inclusion,
            base=k.base_paid,
            tip=k.priority_paid,
            totale=k.paid,
            solo_base=totals,
            base_submit=k.inclusion * ids.base_submit_wei / 1e9,
        )
    ).to_csv(dest / "conto_p50.csv", index=False)
    print("PASS common", rows[0], flush=True)


def summarize(d):
    stats = ex.summary(d)
    amounts = d.sum()
    inc = amounts.inclusion
    cdf = amounts[INC].to_numpy().cumsum()
    np.testing.assert_allclose(cdf[-1], inc, rtol=1e-13)
    np.testing.assert_allclose(amounts.mass_steps, 5 * inc - cdf[:-1].sum(), atol=1e-9)
    ratio = inc if inc else np.nan
    return dict(
        **stats,
        seconds=amounts.mass_latency_sec / ratio,
        seconds_submit=amounts.mass_submit_latency_sec / ratio,
        censored_blocks=amounts.blocks_to_inclusion_or_deadline / len(d),
        attempts=amounts.attempt_mass,
        out_mass=amounts.unsupported_attempt_mass,
        out_pct=100 * amounts.unsupported_attempt_mass / amounts.attempt_mass
        if amounts.attempt_mass
        else np.nan,
        out_fresh=amounts.unsupported_fresh_mass,
        raises_visible=amounts.replacement_mass,
        **{f"h{i}_pct": 100 * amounts[col] / ratio for i, col in enumerate(INC, 1)},
        **{f"cum{i}_pct": 100 * x / len(d) for i, x in enumerate(cdf, 1)},
    )


def boot_values(ids, d):
    values = np.column_stack(
        [
            np.ones(len(ids)),
            d[
                [
                    "inclusion",
                    "mass_steps",
                    "paid",
                    "base_paid",
                    "priority_paid",
                    "blocks_to_inclusion_or_deadline",
                ]
            ],
        ]
    )
    n, inc, steps, paid, base, tip, stop = resample(ids, values).T
    denom = np.where(inc > 0, inc, np.nan)
    return np.column_stack(
        [100 * inc / n, steps / denom, paid / denom, base / denom, tip / denom, paid / n, stop / n]
    )


def compare(a, b, x, y):
    diff = np.array([a[m] - b[m] for m in METRICS])
    di, dt, dc = diff[:3]
    exact = abs(di) <= 0.10 and abs(dt) <= 0.25
    status = "parita" if exact else ("solo_inclusione" if abs(di) <= 0.10 else "non_comparabile")
    dominance = "nessuna"
    if di >= -1e-10 and dt <= 1e-12 and dc < -1e-12:
        dominance = "sinistra"
    if di <= 1e-10 and dt >= -1e-12 and dc > 1e-12:
        dominance = "destra"
    row = dict(
        scenario=a["scenario"],
        left=a["policy"],
        right=b["policy"],
        status=status,
        dominance=dominance,
        n=a["n"],
        valid_draws=int(np.isfinite(x - y).all(1).sum()),
    )
    limits = np.nanquantile(x - y, [0.025, 0.975], axis=0)
    for i, m in enumerate(METRICS):
        row[m], row[m + "_lo"], row[m + "_hi"] = diff[i], *limits[:, i]
    return row


def cache_path(dest, scenario, name):
    if scenario == "delay_1" and name.startswith("K"):
        scenario = "instant"
    return dest / "cache" / scenario / (name + ".parquet")


def analyze(dest):
    ids = pd.read_csv(dest / "origini.csv")
    common(dest, ids)
    grid = pd.read_csv(SRC / "sweep.csv").set_index("policy").M_gwei.to_dict()
    all_rows, contrasts, levels = [], [], []
    for sc in SCENARIOS:
        stats, boots = {}, {}
        for name in [*OTHERS, *(["M4"] if sc == "original" else grid)]:
            d = pd.read_parquet(cache_path(dest, sc, name), columns=COLUMNS)
            assert len(d) == len(ids)
            for label, ix in groups(ids).items():
                row = dict(
                    scenario=sc,
                    policy=name,
                    M_gwei=grid.get(name),
                    gruppo=label,
                    **summarize(d[ix]),
                )
                all_rows.append(row)
                if label == "totale":
                    stats[name] = row
            boots[name] = boot_values(ids, d)
            ci = np.nanquantile(boots[name], [0.025, 0.975], axis=0)
            for i, metric in enumerate(METRICS):
                levels.append(
                    dict(
                        scenario=sc,
                        policy=name,
                        metric=metric,
                        value=stats[name][metric],
                        lo=ci[0, i],
                        hi=ci[1, i],
                    )
                )
        pairs = [(m, o) for m in stats if m in grid for o in OTHERS]
        pairs += [(m, "M4") for m in stats if m in grid and m != "M4"]
        pairs += [(f"K{i}", "K100") for i in K if i != 100]
        for a, b in pairs:
            contrasts.append(compare(stats[a], stats[b], boots[a], boots[b]))
        print("PASS", sc, len(stats), len(pairs), flush=True)
    results = pd.DataFrame(all_rows)
    total = results.query("gruppo=='totale'").copy()
    total.to_csv(dest / "risultati.csv", index=False)
    results.query("gruppo!='totale'").to_csv(dest / "strati.csv", index=False)
    pd.DataFrame(levels).to_csv(dest / "intervalli.csv", index=False)
    pd.DataFrame(contrasts).to_csv(dest / "confronti.csv", index=False)
    days = results[results.gruppo.str.contains("/07")].set_index(["scenario", "gruppo", "policy"])
    delta = []
    for rec in contrasts:
        for day in ("20/07", "21/07"):
            a, b = [days.loc[(rec["scenario"], day, rec[k]), METRICS] for k in ("left", "right")]
            delta.append(
                dict(
                    scenario=rec["scenario"],
                    day=day,
                    left=rec["left"],
                    right=rec["right"],
                    **(a - b).to_dict(),
                )
            )
    pd.DataFrame(delta).to_csv(dest / "delta_giorni.csv", index=False)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
