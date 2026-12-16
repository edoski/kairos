"""Reprice fixed decisions and pair all comparisons on the same UTC origins."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .experiment import (
    CFG,
    DELAY,
    FIXED,
    GWEI,
    KEY,
    ROLL,
    Experiment,
    analysis,
    bellman,
    mix,
    replay,
    summary,
    versions,
)


def contrast(row, ref):
    inc = row["inclusion_pct"] - ref["inclusion_pct"]
    wait = row["wait_blocks"] - ref["wait_blocks"]
    result = dict(
        delta_pp=inc,
        delta_wait=wait,
        comparable=abs(inc) <= CFG["inclusion_tolerance_pp"]
        and abs(wait) <= CFG["wait_tolerance_blocks"],
    )
    for k in ("cost_incl", "spend_origin"):
        d = row[k] - ref[k]
        result["delta_" + k] = d
        result["delta_" + k + "_pct"] = 100 * d / ref[k] if ref[k] else np.nan
    return result


def compare_selected(frames, scenario, focus, m4):
    # Reuse the protocol's paired 3 h clusters, 5000 draws and UTC days. The common
    # accounting objective is only an input for paired(); omit J from the output.
    stats, daily = [], []
    for name in frames:
        df = frames[name].set_index("origin")
        df["objective"] = df.paid + (1 - df.inclusion) * (m4 / GWEI)
        frames[name] = df
    for name in focus:
        for ref in [*FIXED, "M4"]:
            if ref == name:
                continue
            keys = dict(kind="direct", scenario=scenario, policy=name, comparator=ref)
            a, b = frames[name], frames[ref]
            np.testing.assert_array_equal(a[["day", "cutoff_ms"]], b[["day", "cutoff_ms"]])
            analysis.paired(a, b, keys, stats, daily)
    outputs = []
    for records in [stats, daily]:
        tab = pd.DataFrame(records)
        tab = tab[tab.metric != "objective"].drop(columns="kind")
        cols = [k for k in ("left", "right", "delta", "lower", "upper") if k in tab]
        tab.loc[tab.metric == "inclusion", cols] *= 100
        tab.loc[tab.metric == "inclusion", "metric"] = "inclusion_pp"
        outputs.append(tab)
    return outputs


def archived_check(frame, saved, scenario, name):
    key = "base" if name == "M4" else name
    for day in ("all", *CFG["cohort_utc"]):
        row = saved.loc[(scenario, key, day)]
        s = summary(frame if day == "all" else frame[frame.day == day])
        np.testing.assert_allclose(
            [s["n"], s["inclusion_pct"] / 100, s["cost_incl"], s["spend_origin"], s["wait_blocks"]],
            [
                row.n,
                row.inclusion,
                row.cost_per_included,
                row.spend_per_origin,
                row.blocks_per_included,
            ],
            atol=1e-12,
            rtol=0,
        )


def analyze(dest):
    ex = Experiment()
    meta = bellman.read_config(dest / "selection.json")
    focus = meta["selected"]
    paths = pd.read_parquet(dest / "percorsi.parquet")
    np.testing.assert_array_equal(paths.origin, ex.origins)
    np.testing.assert_array_equal(paths[KEY[1:]], ex.common[KEY[1:]])
    candidates = pd.read_csv(dest / "sweep.csv")
    assert not candidates.bids_over_M.any()
    saved = pd.read_csv(DELAY).set_index(["scenario", "policy", "period"])
    baselines = replay.baseline_plans(ex.origins, ex.blocks, ex.m4)
    plans = {n: baselines[n] for n in FIXED[:-1]}
    plans.update({n: np.stack(paths[n]) for n in focus})
    inst = {n: ex.evaluate(q, n) for n, q in plans.items()}
    inst["ramp_mix"] = mix(inst, ex.mix)

    traces, commons = [], []
    for name in focus + ["M3", "M5"]:
        frame = inst[name] if name in inst else ex.evaluate(np.stack(paths[name]), name)
        for ref in ["M4", ROLL]:
            pair = replay.common_inclusions(frame, inst[ref]).sum()
            mass = pair.both_included
            commons.append(
                dict(
                    policy=name,
                    comparator=ref,
                    both_mass=mass,
                    cost_both=pair.left_paid_both / mass,
                    reference_both=pair.right_paid_both / mass,
                )
            )
        counts = frame.groupby(versions.Q).size().sort_values(ascending=False)
        for q, n in counts.items():
            traces.append(dict(policy=name, n=n, **dict(zip(versions.Q, q, strict=True))))
    pd.DataFrame(traces).to_csv(dest / "azioni.csv", index=False)
    pd.DataFrame(commons).to_csv(dest / "inclusioni_comuni.csv", index=False)

    all_rows, contrasts, day_rows, stats, daily = [], [], [], [], []
    for scenario in ("instant", "delay_1"):
        frames = {
            name: (frame if scenario == "instant" else ex.delay(frame))
            for name, frame in inst.items()
            if name != "ramp_mix"
        }
        frames["ramp_mix"] = mix(frames, ex.mix)
        for name in ["M4", *FIXED]:
            archived_check(frames[name], saved, scenario, name)
        for name, frame in frames.items():
            for day in CFG["cohort_utc"]:
                day_rows.append(
                    dict(
                        scenario=scenario, policy=name, day=day, **summary(frame[frame.day == day])
                    )
                )
        points = {n: dict(policy=n, reason="benchmark", **summary(frames[n])) for n in FIXED}
        for row in candidates.to_dict("records"):
            name = row["policy"]
            if scenario == "instant":
                if name in focus:
                    check = summary(frames[name])
                    for k, v in check.items():
                        np.testing.assert_allclose(row[k], v, rtol=1e-14, atol=1e-14)
                points[name] = row
            elif name in focus:
                points[name] = dict(
                    policy=name, M_gwei=row["M_gwei"], reason=row["reason"], **summary(frames[name])
                )
        for name, row in points.items():
            result = dict(scenario=scenario, **row)
            for ref, suffix in [(ROLL, "_rolling"), ("M4", "_M4")]:
                result.update({k + suffix: v for k, v in contrast(row, points[ref]).items()})
            if name not in FIXED:
                for ref in FIXED:
                    contrasts.append(
                        dict(
                            scenario=scenario,
                            policy=name,
                            M_gwei=row["M_gwei"],
                            comparator=ref,
                            **contrast(row, points[ref]),
                        )
                    )
            # Nondominance only in the two displayed dimensions, on the finite set.
            x, y = row["inclusion_pct"], row["cost_incl"]
            result["frontier_2d"] = np.isfinite(y) and not any(
                p["inclusion_pct"] >= x
                and p["cost_incl"] <= y
                and (p["inclusion_pct"] > x or p["cost_incl"] < y)
                for p in points.values()
            )
            all_rows.append(result)
        a, b = compare_selected(frames, scenario, focus, ex.m4)
        stats.append(a)
        daily.append(b)
    df = pd.DataFrame(all_rows)
    cols = ["scenario", "policy", "M_gwei", "reason", *summary(inst[ROLL])]
    df[cols + [c for c in df if c not in cols]].to_csv(
        dest / "frontiera.csv", index=False, na_rep="NA"
    )
    pd.DataFrame(contrasts).to_csv(dest / "confronti.csv", index=False, na_rep="NA")
    pd.DataFrame(day_rows).to_csv(dest / "giorni.csv", index=False)
    pd.concat(stats).to_csv(dest / "appaiati.csv", index=False)
    pd.concat(daily).to_csv(dest / "delta_giorni.csv", index=False)
    print("Validated both scenarios on all archived benchmarks and days.")


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
