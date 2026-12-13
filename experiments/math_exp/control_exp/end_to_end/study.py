"""Common historical market, predeclared policies, exact execution and paired diagnostics."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.mempool_audit import sha256

OUT = Path("outputs/control_exp/end_to_end")
PILOT = Path("outputs/control_exp/mempool_pilot/2026-07-19")
TIMING = Path("outputs/control_exp/distributional_bellman")
PACKAGE = Path(__file__).parent
SEED = 20261211
ALPHAS = (0.80, 0.90, 0.95, 0.99)
MAIN = ("bellman_ar", "bellman_sequential")
INC = [f"inc_{j}" for j in range(1, 6)]


def persist(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def held_quotes(submit, quote, cap):
    """Submit and hold at an integer bid, or stay inactive for the full horizon."""
    submit = np.asarray(submit)
    quote = np.asarray(quote)
    if np.any(~np.isin(submit, range(1, 7))) or not np.isfinite(quote).all():
        raise ValueError("Invalid submit slot or quote")
    if np.any(quote < 0) or np.any(quote != np.floor(quote)):
        raise ValueError("Expected whole nonnegative wei")
    return np.where(np.arange(1, 6) >= submit[:, None], np.minimum(quote, int(cap))[:, None], -1)


def prepare(split, pilot=False, sigma=4):
    episodes = pd.read_parquet(OUT / "cohort/episodes.parquet")
    origins = episodes.loc[episodes.split.eq(split), "parent_height"].sort_values().to_numpy()
    if pilot:
        origins = origins[:32]
    if len(origins) == 0 or len(np.unique(origins)) != len(origins):
        raise ValueError("Missing or repeated origins")
    blocks = pd.read_parquet(OUT / "cohort/blocks.parquet").set_index("parent_height")
    common = blocks.loc[origins, ["day", "cutoff_ms", "x", "base_wei"]].copy()
    train = blocks.loc[blocks.split.eq("train") & blocks.warmup_complete]
    for name, field in [("regime_fullness", "x"), ("regime_base", "base_wei")]:
        edges = np.quantile(train[field], [1 / 3, 2 / 3])
        common[name] = np.array(["T1", "T2", "T3"])[np.searchsorted(edges, common[field])]
    ps = json.loads((PILOT / "phase7_5/configuration.json").read_text())["penalties_wei"]
    penalty = ps[str(sigma)]
    rolling = pd.read_parquet(OUT / "rolling_actions.parquet").set_index("origin").loc[origins]
    plans = {
        f"rolling_p{q}": held_quotes(rolling.submit_step, rolling[f"tip_p{q}_wei"], penalty)
        for q in ([25, 50, 75] if sigma == 4 else [50])
    }
    plans["immediate_p50"] = held_quotes(np.ones(len(origins)), rolling.immediate_p50_wei, penalty)
    if sigma == 4 and "tip_p50_observed_wei" in rolling:
        plans["rolling_visible_p50"] = held_quotes(
            rolling.submit_step, rolling.tip_p50_observed_wei, penalty
        )
    if sigma == 4:
        sensitivity = pd.read_parquet(OUT / "rolling/cap_sensitivity.parquet").set_index("origin")
        plans["rolling_nonbinding_p50"] = held_quotes(
            rolling.submit_step, sensitivity.loc[origins, "tip_p50_nonbinding_wei"], penalty
        )
    curves = ["priority_log", "conditional_log"] if sigma == 4 else ["priority_log"]
    paths = pd.concat(
        [
            pd.read_parquet(OUT / f"bellman/{split}_{family}_{curve}_{sigma}.parquet")
            for family in ["ar", "sequential"]
            for curve in curves
        ],
        ignore_index=True,
    )
    for name, rows in paths.groupby("policy"):
        if (
            not rows.split.eq(split).all()
            or not rows.penalty_k.eq(sigma).all()
            or not rows.groupby("parent_height").step.count().eq(5).all()
        ):
            raise ValueError(f"{name}: incomplete or mixed action checkpoint")
        piv = rows.pivot(index="parent_height", columns="step", values="q_wei")
        matrix = piv.loc[origins, range(1, 6)].fillna(-1).to_numpy(dtype=np.int64)
        if ((matrix < -1) | (matrix > int(penalty))).any() or (np.diff(matrix) < 0).any():
            raise ValueError(f"{name}: infeasible sequence")
        plans[name] = matrix
        if sigma == 4 and name in MAIN:
            submit = np.where((matrix >= 0).any(axis=1), (matrix >= 0).argmax(axis=1) + 1, 6)
            bid_parent = origins + np.minimum(submit, 5) - 1
            q = blocks.loc[bid_parent, "p50_wei"].to_numpy()
            plans[f"{name}_timing_p50"] = held_quotes(submit, q, penalty)
    if set(MAIN) - plans.keys():
        raise ValueError("Primary Bellman actions missing")
    if sigma == 4:
        days = sorted(common.day.unique())
        lbf = pd.concat(
            [pd.read_parquet(OUT / f"laurent/actions_{day}.parquet") for day in days]
        ).rename(columns={"parent_height": "origin"})
        for alpha in ALPHAS:
            rows = lbf.loc[np.isclose(lbf.alpha, alpha)].set_index("origin").loc[origins]
            plans[f"laurent_{int(round(alpha * 100))}"] = held_quotes(
                np.ones(len(origins)), rows.q_wei, penalty
            )
    return origins, common, blocks, plans, penalty


def support_bounds(probabilities, supported, bids, fees, penalty):
    """Allow any hazard in unsupported active cells, along the observed market path."""
    p = probabilities
    active = bids >= 0
    free = active & ~supported
    result = {}
    for key, paid, end in [
        ("objective", fees + np.maximum(bids, 0), penalty),
        ("paid", fees + np.maximum(bids, 0), 0.0),
        ("inclusion", np.ones_like(fees), 0.0),
    ]:
        lo = hi = np.full(len(p), end, dtype=float)
        for j in reversed(range(5)):
            stop = paid[:, j]
            next_lo = (1 - p[:, j]) * lo + p[:, j] * stop
            next_hi = (1 - p[:, j]) * hi + p[:, j] * stop
            lo = np.where(free[:, j], np.minimum(stop, lo), next_lo)
            hi = np.where(free[:, j], np.maximum(stop, hi), next_hi)
        result[key + "_lower"] = lo
        result[key + "_upper"] = hi
    return pd.DataFrame(result)


def matching_rule(validation):
    values = (
        validation.assign(reliability=validation[INC].sum(axis=1))
        .groupby("policy")
        .reliability.mean()
    )
    available = {n: values[n] for n in values.index if n.startswith("laurent_")}
    rows = []
    for model in MAIN:
        target = values[model]
        candidates = []
        for left, right in combinations(sorted(available), 2):
            a, b = available[left], available[right]
            if min(a, b) <= target <= max(a, b) and a != b:
                candidates.append((abs(b - a), left, right, float((target - a) / (b - a))))
        for name, point in available.items():
            if abs(point - target) < 1e-14:
                candidates.append((0.0, name, name, 0.0))
        pair = min(candidates) if candidates else (None, None, None, None)
        rows.append(
            dict(
                model=model,
                validation_target=float(target),
                left=pair[1],
                right=pair[2],
                right_weight=pair[3],
                validation_laurent=available,
            )
        )
    return rows


def matched_table(test, rule):
    records = []
    for r in rule:
        if r["left"] is None:
            continue

        def at(name):
            return test.loc[test.policy.eq(name)].set_index("origin").sort_index()

        left, right, model = (at(r[k]) for k in ("left", "right", "model"))
        if not (left.index.equals(model.index) and right.index.equals(model.index)):
            raise ValueError("Unpaired mixture")
        w = r["right_weight"]
        for metric, columns in [
            ("paid", ["base_paid", "priority_paid"]),
            ("objective", ["base_paid", "priority_paid", "penalty"]),
            ("inclusion", INC),
        ]:
            comparator = (1 - w) * left[columns].sum(axis=1) + w * right[columns].sum(axis=1)
            own = model[columns].sum(axis=1)
            delta = own - comparator
            groups = (
                pd.DataFrame({"value": delta, "day": model.day})
                .groupby("day")
                .value.agg(["sum", "count"])
            )
            idx = np.random.default_rng(2026).integers(len(groups), size=(5000, len(groups)))
            reps = groups["sum"].to_numpy()[idx].sum(axis=1) / groups["count"].to_numpy()[idx].sum(
                axis=1
            )
            records.append(
                dict(
                    model=r["model"],
                    metric=metric,
                    n=len(model),
                    own=own.mean(),
                    comparator=comparator.mean(),
                    delta=delta.mean(),
                    lo=np.quantile(reps, 0.025),
                    hi=np.quantile(reps, 0.975),
                )
            )
    return pd.DataFrame(
        records, columns=["model", "metric", "n", "own", "comparator", "delta", "lo", "hi"]
    )


def run(split, pilot=False, sigma=4, age_reset=False, shared_rank=False):
    from .execution import load_environment

    started = perf_counter()
    origins, common, blocks, plans, penalty = prepare(split, pilot, sigma)
    env = load_environment(Path.cwd())
    kind = "pilot" if pilot else split
    if sigma != 4:
        kind += f"_m{sigma}"
    if age_reset:
        kind += "_age_reset"
    if shared_rank:
        kind += "_shared_rank"
    dest = OUT / "replay" / kind
    dest.mkdir(parents=True, exist_ok=True)
    exact, checks, bounds = [], [], []
    fees = np.column_stack([blocks.loc[origins + j, "next_base_wei"].to_numpy() for j in range(5)])
    for name, plan in plans.items():
        frame = env.replay(
            origins,
            plan,
            penalty,
            name,
            mode="compact",
            age_reset=age_reset,
            shared_rank=shared_rank,
        )
        frame = frame.join(common.drop(columns=["day"]), on="origin", validate="many_to_one")
        if len(frame) != len(origins) or not np.array_equal(frame.origin, origins):
            raise ValueError("Execution returned a different cohort")
        inc = frame[INC].sum(axis=1)
        if not np.allclose(frame.penalty, (1 - inc) * (penalty / 1e9)):
            raise ValueError("Terminal mass reconciliation")
        if not np.allclose(frame.base_paid, (frame[INC].to_numpy() * fees).sum(axis=1) / 1e9):
            raise ValueError("Paid base fee reconciliation")
        if not np.allclose(
            frame.priority_paid, (frame[INC].to_numpy() * np.maximum(plan, 0)).sum(axis=1) / 1e9
        ):
            raise ValueError("Paid tip reconciliation")
        exact.append(frame)
        if sigma == 4 and not age_reset and not shared_rank:
            p, supported = env.hazards(origins, plan)
            bb = support_bounds(p, supported, plan, fees, penalty)
            ss = np.column_stack([np.ones(len(p)), np.cumprod(1 - p[:, :-1], axis=1)])
            bb["unsupported_attempt_mass"] = (ss * ((plan >= 0) & ~supported)).sum(axis=1)
            bb["attempt_mass"] = (ss * (plan >= 0)).sum(axis=1)
            bb["origin"], bb["policy"] = origins, name
            bounds.append(bb)
            crn = env.replay(origins, plan, penalty, name, mode="crn", draws=8, seed=SEED)
            checks.append(crn)
    table = pd.concat(exact, ignore_index=True)
    persist(table, dest / "exact.parquet")
    if bounds:
        persist(pd.concat(bounds, ignore_index=True), dest / "bounds.parquet")
        persist(pd.concat(checks, ignore_index=True), dest / "crn.parquet")
    if split == "validation" and not pilot and sigma == 4 and not age_reset and not shared_rank:
        (dest / "matching.json").write_text(json.dumps(matching_rule(table), indent=2))
    if split == "test" and not pilot and sigma == 4 and not age_reset and not shared_rank:
        rule = json.loads((OUT / "replay/validation/matching.json").read_text())
        matched_table(table, rule).to_csv(dest / "matched.csv", index=False)
    (dest / "run.json").write_text(
        json.dumps(
            {
                "split": split,
                "origins": len(origins),
                "policies": list(plans),
                "M_wei": penalty,
                "age_reset": age_reset,
                "shared_rank": shared_rank,
                "seed_crn": SEED,
                "seconds": perf_counter() - started,
                "parent_height_sha256": hashlib.sha256(origins.astype("<i8").tobytes()).hexdigest(),
                "result_sha256": sha256(dest / "exact.parquet"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["validation", "test"])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--sigma", type=int, choices=[3, 4, 5], default=4)
    parser.add_argument("--age-reset", action="store_true")
    parser.add_argument("--shared-rank", action="store_true")
    args = parser.parse_args()
    run(args.split, args.pilot, args.sigma, args.age_reset, args.shared_rank)
