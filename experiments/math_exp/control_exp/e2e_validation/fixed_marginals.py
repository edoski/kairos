"""Cross-bid rank couplings that reproduce every fitted fixed-bid time distribution."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import policies, survival

OUT = Path("outputs/control_exp/e2e_validation/fixed_marginals")


def interval_mass(left, right):
    """First-hit probabilities for five intervals of the same uniform random variable."""
    if (
        left.shape != right.shape
        or left.ndim != 2
        or left.shape[1] != 5
        or not np.isfinite(left + right).all()
        or np.any((left < 0) | (right > 1) | (right < left))
    ):
        raise ValueError("Invalid rank intervals")
    edges = np.sort(np.column_stack((left, right)), axis=1)
    widths = np.diff(edges, axis=1)
    mid = (edges[:, :-1] + widths / 2)[:, :, None]
    hit = (mid > left[:, None, :]) & (mid <= right[:, None, :])
    first = np.where(hit.any(axis=2), hit.argmax(axis=2), -1)
    return np.column_stack([np.sum(widths * (first == j), axis=1) for j in range(5)])


def bounds_for_bids(env, heights, bids):
    active = bids >= 0
    left, right = np.zeros_like(bids, dtype=float), np.zeros_like(bids, dtype=float)
    for step in range(5):
        q = bids[:, [step]]
        constant_plan = np.where(active & (q >= 0), q, -1)
        p, _ = env.hazards(heights, constant_plan)
        # A hypothetical constant bid must start at the actual submit slot.
        right[:, step] = (1 - np.prod(1 - p[:, : step + 1], axis=1)) * active[:, step]
        left[:, step] = (1 - np.prod(1 - p[:, :step], axis=1)) * active[:, step]
    return left, right


def run(split, pilot=False):
    heights, common, blocks, plans, m = policies.prepare(split, pilot=pilot)
    fees = (
        blocks.base_wei.loc[(heights[:, None] + np.arange(1, 6)).ravel()].to_numpy().reshape(-1, 5)
    )
    env = survival.load_environment(Path.cwd())
    rows = []
    for name, bids in plans.items():
        left, right = bounds_for_bids(env, heights, bids)
        common_rank = {
            "slot": interval_mass(left, right),
            "catch_up": np.diff(np.maximum.accumulate(right, axis=1), prepend=0.0, axis=1),
        }
        fixed = ~np.any((bids[:, :-1] >= 0) & (bids[:, :-1] != bids[:, 1:]), axis=1)
        p, _ = env.hazards(heights, bids)
        fitted = np.diff(1 - np.cumprod(1 - p, axis=1), prepend=0.0, axis=1)
        # A transport stress changes only surviving orders that actually raise.
        # All constant offers keep the same factual calibration in every slot.
        raised = np.column_stack(
            (np.zeros(len(bids), bool), (bids[:, :-1] >= 0) & (bids[:, 1:] > bids[:, :-1]))
        )
        common_rank["unexecuted_after_raise"] = fitted * ~np.maximum.accumulate(raised, axis=1)
        opening = bids[np.arange(len(bids)), np.argmax(bids >= 0, axis=1)]
        hold = np.where(bids >= 0, opening[:, None], -1)
        hold_p, _ = env.hazards(heights, hold)
        common_rank["opening_competitiveness"] = np.diff(
            1 - np.cumprod(1 - hold_p, axis=1), prepend=0.0, axis=1
        )
        common_rank["primary"] = fitted
        for label, mass in common_rank.items():
            np.testing.assert_allclose(mass[fixed], fitted[fixed], atol=2e-15, rtol=0)
            inclusion = mass.sum(axis=1)
            base = (mass * fees).sum(axis=1) / 1e9
            tip = (mass * np.maximum(bids, 0)).sum(axis=1) / 1e9
            frame = pd.DataFrame(
                dict(
                    origin=heights,
                    day=common.day.to_numpy(),
                    policy=name,
                    coupling=label,
                    inclusion=inclusion,
                    base=base,
                    tip=tip,
                    paid=base + tip,
                    objective=base + tip + (1 - inclusion) * m / 1e9,
                    latency_numerator=mass @ np.arange(1, 6),
                )
            )
            rows.append(frame)
    frame = pd.concat(rows, ignore_index=True)
    label = "pilot" if pilot else split
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT / f"{label}.parquet", index=False)
    cols = ["inclusion", "base", "tip", "paid", "objective", "latency_numerator"]
    summary = frame.groupby(["coupling", "policy"])[cols].mean()
    summary["latency_if_included"] = summary.latency_numerator / summary.inclusion
    summary.to_csv(OUT / f"{label}_summary.csv")
    if pilot:
        return
    contrast = []
    for law, slab in frame.groupby("coupling"):
        ar = slab[slab.policy.eq("bellman_ar")].set_index("origin")
        for name, group in slab.groupby("policy"):
            group = group.set_index("origin").loc[ar.index]
            delta = ar[cols] - group[cols]
            for metric in ("objective", "inclusion", "paid"):
                daily = delta[metric].groupby(ar.day).mean()
                contrast.append(
                    dict(
                        coupling=law,
                        reference=name,
                        metric=metric,
                        delta=delta[metric].mean(),
                        day_min=daily.min(),
                        day_max=daily.max(),
                    )
                )
    contrast = pd.DataFrame(contrast)
    contrast.to_csv(OUT / f"{label}_contrasts.csv", index=False)
    endpoint = contrast.pivot(index=["reference", "metric"], columns="coupling", values="delta")
    span = endpoint.primary - endpoint.unexecuted_after_raise
    retention = -endpoint.unexecuted_after_raise / span.where(span.abs() > 1e-14)
    endpoint["break_even_retention"] = retention.where(retention.between(0, 1))
    endpoint.to_csv(OUT / f"{label}_retention.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "validation", "test"))
    args = parser.parse_args()
    run("validation" if args.stage == "pilot" else args.stage, args.stage == "pilot")
