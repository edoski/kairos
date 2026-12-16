"""Rescore only the frozen survivor paths. Check the ledger at every opportunity."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .replica import SRC, K, Q, delayed, ex, quote, scaled
from .support import BANDS, band

INC = ex.analysis.INC
PROB = ex.analysis.PROB
BASE = ex.versions.BASE
SUP = [f"support_{j}" for j in range(1, 6)]
COLUMNS = [
    *ex.CASH,
    *INC,
    "attempt_mass",
    "unsupported_attempt_mass",
    "fresh_attempt_mass",
    "unsupported_fresh_mass",
    "mass_latency_sec",
    "mass_submit_latency_sec",
    "blocks_to_inclusion_or_deadline",
    "replacement_mass",
]
SCENARIOS = ["instant", "delay_1", "original"]


def run(dest):
    ex.check_inputs()
    origins, common, blocks = ex.replay.load_cohort("test")
    envs = ex.versions.environments(blocks)
    m = ex.replay.penalty_wei()
    plans = ex.replay.baseline_plans(origins, blocks, m)
    submit, raw = quote(origins, blocks, plans[ex.ROLL])
    paths = pd.read_parquet(SRC / "percorsi.parquet")
    np.testing.assert_array_equal(paths.origin, origins)
    refs = {
        "K100": pd.read_parquet(dest / "rolling_p50.parquet"),
        "M4": pd.read_parquet(dest / "base.parquet"),
    }
    selection = json.loads((SRC / "selection.json").read_text())
    rule = selection["mix"]
    fees = refs["K100"][BASE].to_numpy()
    k = refs["K100"]
    assert np.array_equal(k.submit_step, submit) and np.array_equal(k.origin, origins)
    pd.DataFrame(
        dict(
            origin=origins,
            day=k.day,
            cutoff_ms=k.cutoff_ms,
            band=k.band,
            submit_step=submit,
            parent=origins + submit - 1,
            raw_wei=raw,
            base_submit_wei=fees[np.arange(len(k)), submit - 1],
            **{b: k[b] for b in BASE},
        )
    ).to_csv(dest / "origini.csv", index=False)
    for scenario in SCENARIOS:
        env = envs["original" if scenario == "original" else "history"]
        folder = dest / "cache" / scenario
        folder.mkdir(parents=True, exist_ok=True)

        def evaluate(name, plan, scenario=scenario, folder=folder, env=env):
            q = delayed(plan) if scenario == "delay_1" else plan
            np.testing.assert_array_equal(q >= 0, plan >= 0)
            path = folder / (name + ".parquet")
            if path.exists():
                return pd.read_parquet(path)
            if scenario == "delay_1" and name.startswith("K"):
                np.testing.assert_array_equal(q, plan)
                return pd.read_parquet(folder.parent / "instant" / path.name)
            if name in refs and scenario == "instant":
                frame = refs[name]
                np.testing.assert_array_equal(frame[Q], q)
            else:
                frame = ex.replay.score(env, origins, common, blocks, q, m, name)
            ex.study.checked(frame, origins, frame.policy.iloc[0], fees, q, m)
            mass = frame[INC].to_numpy()
            np.testing.assert_allclose(frame.mass_steps, mass @ np.arange(1, 6), atol=1e-14)
            np.testing.assert_allclose(frame.base_paid, (mass * fees).sum(1) / 1e9, atol=1e-14)
            np.testing.assert_allclose(
                frame.priority_paid, (mass * np.maximum(q, 0)).sum(1) / 1e9, atol=1e-14
            )
            np.testing.assert_allclose(
                frame.mass_steps + 5 * (frame.pending + frame.no_submit),
                frame.blocks_to_inclusion_or_deadline,
                atol=1e-14,
            )
            if name.startswith("K"):
                np.testing.assert_array_equal(frame.submit_step, submit)
                assert frame.replacement_mass.eq(0).all()
                if name == "K0":
                    assert frame.priority_paid.eq(0).all() and (q[:, -1] == 0).all()
                    assert not np.array_equal(mass, k[INC])
            frame = frame[[*COLUMNS, *PROB, *SUP, *Q]]
            tmp = path.with_suffix(".tmp")
            frame.to_parquet(tmp, index=False)
            tmp.replace(path)
            return frame

        b = evaluate("M4", np.stack(paths.M4))
        offers, coverage = [], []
        for pct in K:
            if pct == 125 and scenario == "instant":
                assert max(row["inc"] for row in offers) < b.inclusion.mean() - 0.001
            plan, before = scaled(submit, raw, pct, m)
            name = f"K{pct}"
            d = evaluate(name, plan)
            q = plan[:, -1]
            same = (d[PROB].to_numpy() == k[PROB].to_numpy()).all(1)
            if scenario == "instant":
                assert np.all(same[band(q) == band(k.q_5)])
                assert np.all(band(q) == band(before))
                offers.append(
                    dict(
                        policy=name,
                        inc=d.inclusion.mean(),
                        raw_mean=before.mean() / 1e9,
                        mean=q.mean() / 1e9,
                        median=np.median(q) / 1e9,
                        maxi=q.max() / 1e9,
                        zero=(q == 0).sum(),
                        clipped=(before > int(m)).sum(),
                        rounded=(raw * pct % 100 != 0).sum(),
                        changed=(q != k.q_5).sum(),
                        unchanged_hazard=same.sum(),
                        clipped_cost_per_inclusion=((before - q) * d.inclusion).sum()
                        / d.inclusion.sum()
                        / 1e9,
                    )
                )
                for i, label in enumerate(BANDS):
                    subset = d[band(q) == i]
                    coverage.append(
                        dict(
                            policy=name,
                            tip_band=label,
                            n=len(subset),
                            included=subset.inclusion.sum(),
                            attempts=subset.attempt_mass.sum(),
                            out=subset.unsupported_attempt_mass.sum(),
                            out_fresh=subset.unsupported_fresh_mass.sum(),
                        )
                    )
        if scenario == "instant":
            print(pd.DataFrame(offers).to_string(index=False), flush=True)
            pd.DataFrame(offers).to_csv(dest / "offerte.csv", index=False)
            pd.DataFrame(coverage).to_csv(dest / "copertura.csv", index=False)

        ramps = {n: evaluate(n, plan) for n, plan in plans.items() if n.startswith("rise_")}
        mixed = (1 - rule["weight"]) * ramps[rule["left"]][COLUMNS] + rule["weight"] * ramps[
            rule["right"]
        ][COLUMNS]
        mixed.to_parquet(folder / "ramp_mix.parquet", index=False)
        if scenario != "original":
            for name in paths.columns:
                if name.startswith("M") and name != "M4":
                    evaluate(name, np.stack(paths[name]))
        print("PASS", scenario, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
