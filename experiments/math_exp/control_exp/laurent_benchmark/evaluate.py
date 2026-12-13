"""Score frozen five-block actions against a common, external July survival law."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..e2e_validation import economics, fixed_marginals, survival
from ..end_to_end import execution, study

OUT = Path("outputs/control_exp/laurent_benchmark/evaluation")
SCENARIOS = ("primary", "frozen", "age_reset", "slot", "catch_up")
DRAWS = 64
SEED = 20261211


def setup(split, pilot, calibrated):
    origins, common, blocks, plans, m4 = study.prepare(split, pilot, 4)
    selected = {
        name: plans[name]
        for name in (
            *study.MAIN,
            "rolling_p50",
            "immediate_p50",
            *(f"laurent_{int(a * 100)}" for a in study.ALPHAS),
        )
    }
    opening = plans["bellman_ar"]
    active = opening >= 0
    quote = opening[np.arange(len(opening)), active.argmax(axis=1)]
    selected["bellman_ar_hold_opening"] = np.where(active, quote[:, None], -1)
    submit = 1 + np.sum(plans["rolling_p50"] < 0, axis=1)
    selected["rolling_origin_p50"] = study.held_quotes(submit, plans["immediate_p50"][:, 0], m4)
    all_plans = {(name, 4): (bids, m4) for name, bids in selected.items()}
    for sigma in (3, 5):
        h, _, _, variants, m = study.prepare(split, pilot, sigma)
        np.testing.assert_array_equal(h, origins)
        all_plans.update({(name, sigma): (variants[name], m) for name in study.MAIN})
    calibrated_file = OUT.parent / f"calibrated/actions_{split}.parquet"
    if calibrated:
        df = pd.read_parquet(calibrated_file)
        if df.duplicated(["parent_height", "alpha"]).any() or set(df.alpha.unique()) != set(
            study.ALPHAS
        ):
            raise ValueError("Invalid calibrated quote panel")
        for a in study.ALPHAS:
            g = df[df.alpha.eq(a)].set_index("parent_height").loc[origins]
            if (g.q_wei > m4).any() or (g.p_pred < 0).any() or (g.p_pred > 1).any():
                raise ValueError("Infeasible calibrated bid or probability")
            all_plans[(f"laurent_cal_{int(a * 100)}", 4)] = (
                study.held_quotes(np.ones(len(g)), g.q_wei, m4),
                m4,
            )
    hashes = {}
    files = [
        study.OUT / "rolling_actions.parquet",
        study.OUT / "cohort/episodes.parquet",
        study.OUT / "cohort/blocks.parquet",
        execution.OUT / "hazard_surface.parquet",
        survival.OUT / "surface.parquet",
        survival.OUT / "selection.json",
    ]
    if calibrated:
        files.append(calibrated_file)
    files.extend(
        study.OUT / f"laurent/actions_{day}.parquet" for day in sorted(common.day.unique())
    )
    for sigma in (3, 4, 5):
        for family in ("ar", "sequential"):
            path = study.OUT / f"bellman/{split}_{family}_priority_log_{sigma}.parquet"
            files.append(path)
            if (
                execution._digest(path)
                != json.loads(path.with_suffix(".json").read_text())["sha256"]
            ):
                raise ValueError(f"Original action checkpoint changed: {path}")
    for path in files:
        hashes[str(path)] = execution._digest(path)
    return origins, common, blocks, all_plans, m4, hashes


def outcomes(heights, bids, hist, frozen):
    p, supported = hist.hazards(heights, bids)
    mass, _ = economics.outcome(p)
    yield "primary", mass, supported, p
    for name, env, reset in [("frozen", frozen, False), ("age_reset", hist, True)]:
        prob, sup = env.hazards(heights, bids, age_reset=reset)
        yield name, economics.outcome(prob)[0], sup, prob
    changed = np.any((bids[:, :-1] >= 0) & (np.diff(bids) > 0), axis=1)
    # Both rank laws reproduce every fixed-offer first-hit law by construction.
    if changed.any():
        left, right = fixed_marginals.bounds_for_bids(hist, heights[changed], bids[changed])
        alternatives = {
            "slot": fixed_marginals.interval_mass(left, right),
            "catch_up": np.diff(np.maximum.accumulate(right, axis=1), prepend=0.0, axis=1),
        }
    for name in ("slot", "catch_up"):
        rank_mass = mass.copy()
        if changed.any():
            rank_mass[changed] = alternatives[name]
        yield name, rank_mass, supported, None


def account(mass, supported, bids, fees, times, m4, m):
    """First inclusion is absorbing; unreached terminal pays M in both regimes."""
    active = bids >= 0
    if (bids < -1).any() or (np.diff(bids) < 0).any() or (bids > m).any():
        raise ValueError("Invalid bid path")
    inclusion = mass.sum(axis=1)
    if (mass < -1e-14).any() or (inclusion > 1 + 1e-14).any() or np.any(mass[~active] != 0):
        raise ValueError("First-hit masses inconsistent with actions")
    tail = np.maximum(0, 1 - inclusion)
    submit = np.argmax(active, axis=1)
    no_submit = ~active.any(axis=1)
    base = (mass * fees).sum(axis=1) / 1e9
    tip = (mass * np.maximum(bids, 0)).sum(axis=1) / 1e9
    reach = np.maximum(0, 1 - np.cumsum(mass, axis=1) + mass)
    attempts = reach * active
    elapsed = (times[:, 1:] - times[:, [0]]) / 1000 - 1
    elapsed_submit = (times[:, 1:] - times[np.arange(len(times)), submit, None]) / 1000 - 1
    paid = base + tip
    return dict(
        inclusion=inclusion,
        base_paid=base,
        priority_paid=tip,
        paid=paid,
        objective=paid + tail * m4 / 1e9,
        objective_policy_M=paid + tail * m / 1e9,
        penalty_common=tail * m4 / 1e9,
        pending=np.where(no_submit, 0.0, tail),
        no_submit=no_submit.astype(float),
        submit_step=np.where(no_submit, np.nan, submit + 1),
        submit_seconds=np.where(
            no_submit, np.nan, (times[np.arange(len(times)), submit] - times[:, 0]) / 1000
        ),
        latency_numerator=mass @ np.arange(1, 6),
        latency_sec_numerator=(mass * elapsed).sum(axis=1),
        submit_to_inclusion_sec_numerator=(mass * elapsed_submit).sum(axis=1),
        attempt_mass=attempts.sum(axis=1),
        unsupported_attempt_mass=(attempts * ~supported).sum(axis=1),
    )


def draw_means(uniforms, p, bids, fees, m4):
    """One draw reuses the same five uniforms at a given parent for every policy."""
    totals = np.zeros((uniforms.shape[1], 3))
    for start in range(0, len(bids), 512):
        sl = slice(start, start + 512)
        hits = uniforms[sl] < p[sl, None, :]
        first = hits.argmax(axis=2)
        inc = hits.any(axis=2)
        price = (fees[sl] + np.maximum(0, bids[sl])) / 1e9
        paid = inc * np.take_along_axis(price, first, axis=1)
        totals += np.stack(
            (inc.sum(axis=0), paid.sum(axis=0), (paid + (~inc) * m4 / 1e9).sum(axis=0)), axis=1
        )
    return totals / len(bids)


def run(stage, calibrated=False):
    started = perf_counter()
    pilot = stage == "pilot"
    split = "validation" if pilot else stage
    origins, common, blocks, plans, m4, hashes = setup(split, pilot, calibrated)
    frozen = execution.load_environment(Path.cwd())
    hist = survival.load_environment(Path.cwd())
    offsets = origins[:, None] - hist.first + np.arange(6)
    fees, times = hist.base[offsets[:, 1:]], hist.time[offsets]
    np.testing.assert_array_equal(
        fees,
        blocks.loc[(origins[:, None] + np.arange(5)).ravel(), "next_base_wei"]
        .to_numpy()
        .reshape(-1, 5),
    )
    np.testing.assert_array_equal(times[:, 0], common.cutoff_ms)
    if (np.diff(times) <= 1000).any():
        raise ValueError("Nonchronological market")
    uniforms = np.stack([np.random.default_rng([SEED, int(h)]).random((DRAWS, 5)) for h in origins])
    OUT.mkdir(parents=True, exist_ok=True)
    file = OUT / f"{stage}.parquet"
    # Keep the exact raw validation panel referenced by the first matching receipt.
    if calibrated and stage == "validation":
        checkpoint = OUT / "validation_raw.parquet"
        raw_freeze = OUT.parent / "metrics/validation_matching_raw.json"
        if raw_freeze.is_file() and not checkpoint.exists():
            if execution._digest(file) != json.loads(raw_freeze.read_text())["validation_sha256"]:
                raise ValueError("Cannot preserve the original raw validation panel")
            checkpoint.hardlink_to(file)
    temporary = file.with_suffix(".tmp")
    writer, rows = None, 0
    draw_records, audit, bounds = [], [], []
    try:
        for (name, sigma), (bids, m) in plans.items():
            for scenario, mass, support, p in outcomes(origins, bids, hist, frozen):
                result = account(mass, support, bids, fees, times, m4, m)
                np.testing.assert_allclose(
                    result["inclusion"] + result["pending"] + result["no_submit"], 1
                )
                frame = pd.DataFrame(
                    dict(
                        origin=origins,
                        day=common.day.to_numpy(),
                        cutoff_ms=times[:, 0],
                        regime_fullness=common.regime_fullness.to_numpy(),
                        regime_base=common.regime_base.to_numpy(),
                        policy=name,
                        sigma=sigma,
                        scenario=scenario,
                        M_wei=m,
                        M_common_wei=m4,
                        **result,
                    )
                )
                for j in range(5):
                    frame[f"inc_{j + 1}"] = mass[:, j]
                    frame[f"q_{j + 1}"] = bids[:, j]
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                writer.write_table(table)
                rows += len(frame)
                if scenario != "primary":
                    continue
                mc = draw_means(uniforms, p, bids, fees, m4)
                exact = frame[["inclusion", "paid", "objective"]].mean().to_numpy()
                for j, metric in enumerate(("inclusion", "paid", "objective")):
                    for n in (8, 32, DRAWS):
                        v = mc[:n, j]
                        draw_records.append(
                            dict(
                                policy=name,
                                sigma=sigma,
                                metric=metric,
                                draws=n,
                                estimate=v.mean(),
                                exact=exact[j],
                                error=v.mean() - exact[j],
                                MC_SE=v.std(ddof=1) / np.sqrt(n),
                            )
                        )
                # Free all unsupported hazards, including every attempt after a raise.
                bound = study.support_bounds(p, support, bids, fees, m4)
                for col in bound:
                    if not col.startswith("inclusion"):
                        bound[col] /= 1e9
                bound["origin"], bound["policy"], bound["sigma"] = origins, name, sigma
                bounds.append(bound)
                audit.append(
                    dict(
                        policy=name,
                        sigma=sigma,
                        origins=len(origins),
                        submitted_now=(bids[:, 0] >= 0).sum(),
                        changed_vs_ar=np.any(bids != plans[("bellman_ar", sigma)][0], axis=1).sum(),
                        distinct_paths=len(np.unique(bids, axis=0)),
                        fraction_attempts_unsupported=frame.unsupported_attempt_mass.sum()
                        / frame.attempt_mass.sum(),
                    )
                )
    finally:
        if writer is not None:
            writer.close()
    if rows != len(origins) * len(plans) * len(SCENARIOS):
        raise ValueError("Incomplete panel")
    temporary.replace(file)
    pd.DataFrame(draw_records).to_csv(OUT / f"{stage}_crn.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / f"{stage}_support_actions.csv", index=False)
    study.persist(pd.concat(bounds, ignore_index=True), OUT / f"{stage}_bounds.parquet")
    receipt = dict(
        stage=stage,
        origins=len(origins),
        rows=rows,
        policy_configurations=len(plans),
        scenarios=SCENARIOS,
        seed=SEED,
        CRN_draws=DRAWS,
        seconds=perf_counter() - started,
        common_M_wei=m4,
        parent_height_sha256=hashlib.sha256(origins.astype("<i8").tobytes()).hexdigest(),
        sha256=execution._digest(file),
        input_sha256=hashes,
    )
    (OUT / f"{stage}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"{stage}: {len(origins)} origins, {rows} rows, {receipt['seconds']:.2f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "validation", "test"])
    parser.add_argument(
        "--calibrated",
        action="store_true",
        help="Include the separate earlier-day calibration sensitivity",
    )
    args = parser.parse_args()
    run(args.stage, args.calibrated)
