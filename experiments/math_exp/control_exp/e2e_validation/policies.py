"""Frozen historical controllers and validation candidates for the five-opportunity experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..end_to_end import study

OUT = Path("outputs/control_exp/e2e_validation/policies")
MILLION = 1_000_000
FIXED = (1, 3, 10, 30, 100, 300)
RAMPS = ((3, 30), (10, 100), (30, 300))
DIAGNOSTIC = np.array([10_000_000, 20_752_041, 20_752_041, 100_000_000, 134_917_278])


def scheduled(submit, offers):
    """Offer number one at submit, then advance only while pending."""
    offers = np.asarray(offers)
    submit = np.asarray(submit)
    if (
        offers.shape != (5,)
        or offers.dtype.kind not in "iu"
        or offers[0] < 0
        or np.any(np.diff(offers.astype(np.int64)) < 0)
        or not np.isin(submit, range(1, 7)).all()
    ):
        raise ValueError("Invalid five-step schedule or submit slot")
    offset = np.arange(1, 6)[None, :] - submit.astype(int)[:, None]
    return np.where(offset < 0, -1, offers[np.maximum(offset, 0)])


def prepare(split, pilot=False, sigma=4):
    if split not in ("validation", "test") or sigma not in (3, 4, 5):
        raise ValueError("Only frozen July validation/replay and M3/M4/M5 are eligible")
    origins, common, blocks, archived, penalty = study.prepare(split, pilot, sigma)
    plans = {
        n: a
        for n, a in archived.items()
        if n
        in (
            "rolling_p50",
            "immediate_p50",
            "bellman_ar",
            "bellman_sequential",
            "bellman_ar_conditional_log",
            "bellman_sequential_conditional_log",
            "rolling_visible_p50",
        )
    }
    immediate = np.ones(len(origins), dtype=int)
    rolling = (plans["rolling_p50"] < 0).sum(axis=1) + 1
    plans["rolling_origin_p50"] = study.held_quotes(rolling, plans["immediate_p50"][:, 0], penalty)
    plans["diagnostic_schedule"] = scheduled(immediate, DIAGNOSTIC)
    plans["rolling_diagnostic_schedule"] = scheduled(rolling, DIAGNOSTIC)
    for level in FIXED:
        plans[f"fixed_{level}m"] = scheduled(immediate, np.full(5, level * MILLION))
    for start, stop in RAMPS:
        offers = np.rint(np.geomspace(start * MILLION, stop * MILLION, 5)).astype("int64")
        plans[f"rise_{start}_{stop}m"] = scheduled(immediate, offers)
    if sigma == 4:
        for family in ("ar", "sequential"):
            path = study.OUT / f"bellman/{split}_{family}_fine_actions_4.parquet"
            receipt = json.loads(path.with_suffix(".json").read_text())
            if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["sha256"]:
                raise ValueError(f"Frozen actions have changed: {path}")
            actions = pd.read_parquet(path).pivot(
                index="parent_height", columns="step", values="q_wei"
            )
            plans[f"bellman_{family}_fine"] = (
                actions.loc[origins, range(1, 6)].fillna(-1).to_numpy("int64")
            )
    for policy, matrix in plans.items():
        if (
            matrix.shape != (len(origins), 5)
            or matrix.dtype.kind not in "iu"
            or np.any(matrix < -1)
            or np.any(matrix > penalty)
            or np.any(np.diff(matrix) < 0)
        ):
            raise ValueError(f"Infeasible paths: {policy}")
    return origins, common, blocks, plans, penalty


def save(split, sigma, pilot):
    origins, _, blocks, plans, penalty = prepare(split, pilot, sigma)
    label = "pilot" if pilot else split
    OUT.mkdir(parents=True, exist_ok=True)
    records, summaries = [], []
    for name, actions in plans.items():
        counts = pd.DataFrame(actions).value_counts()
        mode = counts.index[0]
        summaries.append(
            dict(
                policy=name,
                origins=len(actions),
                distinct_paths=len(counts),
                mode_count=counts.iloc[0],
                mode_wei=" ".join(map(str, mode)),
                immediate=(actions[:, 0] >= 0).sum(),
                exact_match_diagnostic=np.all(actions == DIAGNOSTIC, axis=1).sum(),
                exact_match_ar=np.all(actions == plans["bellman_ar"], axis=1).sum(),
            )
        )
        records.append(
            pd.DataFrame(
                dict(
                    origin=np.repeat(origins, 5),
                    step=np.tile(np.arange(1, 6, dtype="int8"), len(origins)),
                    q_wei=actions.ravel(),
                    policy=name,
                    role=split,
                    sigma=sigma,
                    M_wei=penalty,
                )
            )
        )
    study.persist(pd.concat(records, ignore_index=True), OUT / f"{label}_m{sigma}.parquet")
    pd.DataFrame(summaries).to_csv(OUT / f"paths_{label}_m{sigma}.csv", index=False)
    if sigma != 4:
        return
    rows = []
    for name in ("rolling_p50", "immediate_p50"):
        submit = (plans[name] < 0).sum(axis=1)
        heights = origins + submit
        lookup = blocks.loc[heights]
        source = lookup.p50_source_height.to_numpy()
        if (source > heights).any():
            raise ValueError("Future quote")
        quoted = lookup.p50_wei.to_numpy()
        np.testing.assert_array_equal(
            np.minimum(quoted, int(penalty)), plans[name][np.arange(len(origins)), submit]
        )
        lag = heights[source >= 0] - source[source >= 0]
        rows.append(
            dict(
                policy=name,
                n=len(origins),
                contemporary=(source == heights).sum(),
                prior=((source >= 0) & (source < heights)).sum(),
                cold=(source < 0).sum(),
                source_lag_median=np.median(lag),
                source_lag_p90=np.quantile(lag, 0.9),
                source_lag_max=np.max(lag),
                above_cap=(quoted > penalty).sum(),
                visible_contemporary=(
                    lookup.p50_observed_source_height.to_numpy() == heights
                ).sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / f"p50_{label}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "validation", "test"))
    args = parser.parse_args()
    for sigma in (4,) if args.stage == "pilot" else (3, 4, 5):
        save("validation" if args.stage == "pilot" else args.stage, sigma, args.stage == "pilot")
