"""Hard plans scored on one frozen history tape. Money in gwei/gas, mass per origin."""

import numpy as np
import pandas as pd

from ..e2e_validation.economics import outcome
from ..end_to_end import bellman
from ..full_control import analysis, replay, study

METRICS = ["fee_included_gwei", "inclusion_pct", "wait_blocks", "fee_origin_gwei", "objective_gwei"]
MASS = [
    "fresh_attempt_mass",
    "pending_attempt_mass",
    "replacement_mass",
    "post_raise_attempt_mass",
    "unsupported_attempt_mass",
    "unsupported_fresh_mass",
    "unsupported_pending_mass",
    "unsupported_raise_mass",
]


def _metrics(sums, counts):
    # Recompute both conditional denominators after every resample.
    paid, included, steps, objective = sums.T
    valid = np.where(included > 0, included, np.nan)
    return np.column_stack(
        [paid / valid, 100 * included / counts, steps / valid, paid / counts, objective / counts]
    )


def _paired(frames, seed, scenario, paired, periods):
    ref = frames["empirical"]
    stamp = pd.to_datetime(ref.cutoff_ms, unit="ms", utc=True)
    stats = {}
    for period in ("3h", "D"):
        dates, ix = np.unique(stamp.dt.floor(period), return_inverse=True)
        counts = np.bincount(ix)
        draws = np.random.default_rng(seed).multinomial(
            len(dates), np.full(len(dates), 1 / len(dates)), size=5000
        )
        for name, frame in frames.items():
            raw = frame[analysis.VARS].to_numpy()
            sums = np.column_stack([np.bincount(ix, weights=v) for v in raw.T])
            stats[name] = (
                _metrics(sums.sum(axis=0, keepdims=True), counts.sum())[0],
                _metrics(draws @ sums, draws @ counts),
                _metrics(sums, counts),
            )
        pairs = [(name, "empirical") for name in frames if name != "empirical"]
        if {"economic", "predictive"} <= frames.keys():
            pairs.append(("economic", "predictive"))
        if {"economic_state", "economic"} <= frames.keys():
            pairs.append(("economic_state", "economic"))
        if {"economic_state", "economic_intercept"} <= frames.keys():
            pairs.append(("economic_state", "economic_intercept"))
        for name, reference in pairs:
            keys = dict(scenario=scenario, policy=name, reference=reference)
            diff = frames[name][analysis.Q].to_numpy() != frames[reference][analysis.Q].to_numpy()
            a, b = stats[name], stats[reference]
            delta = a[0] - b[0]
            table = pd.DataFrame(a[2] - b[2], columns=METRICS)
            table["visible_paths_changed"] = np.bincount(
                ix[diff.any(axis=1)], minlength=len(counts)
            )
            table["visible_slots_changed"] = np.bincount(ix, weights=diff.sum(axis=1)).astype(int)
            periods[period].append(table.assign(**keys, utc_start=dates, n=counts))
            if period == "3h":
                # Any zero-inclusion resample leaves the conditional interval undefined.
                lo, hi = np.quantile(a[1] - b[1], [0.025, 0.975], axis=0)
                comparable = abs(delta[1]) <= 0.10 and abs(delta[2]) <= 0.25
                for j, metric in enumerate(METRICS):
                    paired.append(
                        dict(
                            **keys,
                            visible_paths_changed=diff.any(axis=1).sum(),
                            visible_slots_changed=diff.sum(),
                            metric=metric,
                            n=len(ref),
                            clusters=len(dates),
                            delta=delta[j],
                            lower=lo[j],
                            upper=hi[j],
                            comparable=comparable,
                        )
                    )


def evaluate(out, origins, common, blocks, plans, env, penalty, seed):
    """Delay only raises by one slot, keeping the originally decided paths fixed."""
    summary, paired, episodes, physical, support = [], [], [], [], []
    periods = {"3h": [], "D": []}
    fees = np.column_stack([blocks.loc[origins + j, "base_wei"] for j in range(1, 6)])

    insufficient = (
        np.column_stack([blocks.loc[origins + j, "gas_used"] for j in range(1, 6)]) < bellman.L
    )
    for scenario in ("instant", "delay_1"):
        frames = {}
        for name, plan in plans.items():
            visible = plan.copy()
            if scenario == "delay_1":
                visible[:, 1:] = np.where(plan[:, :-1] >= 0, plan[:, :-1], plan[:, 1:])
            frame = replay.score(env, origins, common, blocks, visible, penalty, name)
            study.checked(frame, origins, name, fees, visible, penalty)
            # history explicitly marks every post-raise attempt as unsupported.
            raised = (visible[:, :-1] >= 0) & (np.diff(visible, axis=1) > 0)
            supported = frame[[f"support_{i}" for i in range(2, 6)]].to_numpy()
            if np.any(raised & supported):
                raise ValueError("Unexpected history support on a replacement")
            frame["unsupported_raise_mass"] = frame.replacement_mass
            frame["scenario"] = scenario
            for i in range(5):
                frame[f"requested_{i + 1}"] = plan[:, i]
            guarded = replay.score(
                env, origins, common, blocks, visible, penalty, name, can_include=~insufficient
            )
            assert not guarded[analysis.INC].to_numpy()[insufficient].any()
            values = _metrics(guarded[analysis.VARS].sum().to_numpy()[None], len(frame))[0]
            physical.append(
                dict(scenario=scenario, policy=name, **dict(zip(METRICS, values, strict=True)))
            )
            _, reach = outcome(frame[analysis.PROB].to_numpy())
            prior = np.column_stack([np.full(len(frame), -1), visible[:, :-1]])
            supported = frame[[f"support_{i}" for i in range(1, 6)]].to_numpy()
            for bid in np.unique(visible[visible >= 0]):
                for action, mask in [
                    ("submit", prior < 0),
                    ("keep", prior == bid),
                    ("raise", (prior >= 0) & (prior < bid)),
                ]:
                    take = (visible == bid) & mask
                    if take.any():
                        support.append(
                            dict(
                                policy=name,
                                scenario=scenario,
                                action=action,
                                tip_wei=bid,
                                slots=take.sum(),
                                mass_per_origin=reach[take].sum() / len(frame),
                                outside_per_origin=reach[take & ~supported].sum() / len(frame),
                            )
                        )
            frames[name] = frame
            episodes.append(frame)
            diff = plan != plans["empirical"]
            stats = _metrics(frame[analysis.VARS].sum().to_numpy()[None], len(frame))[0]
            summary.append(
                dict(
                    scenario=scenario,
                    policy=name,
                    insufficient_slots=int(insufficient.sum()),
                    hit_on_insufficient_per_origin=frame[analysis.INC]
                    .to_numpy()[insufficient]
                    .sum()
                    / len(origins),
                    n=len(frame),
                    **dict(zip(METRICS, stats, strict=True)),
                    **frame[MASS].mean().to_dict(),
                    wait_censored_blocks=frame.blocks_to_inclusion_or_deadline.mean(),
                    no_submit_pct=100 * frame.no_submit.mean(),
                    pending_pct=100 * frame.pending.mean(),
                    different_paths=diff.any(axis=1).sum(),
                    different_slots=diff.sum(),
                )
            )
        _paired(frames, seed, scenario, paired, periods)
    pd.DataFrame(support).to_csv(out / "bid_support.csv", index=False)
    pd.DataFrame(physical).to_csv(out / "gas_sensitivity.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    for period, suffix in (("3h", "blocks"), ("D", "days")):
        pd.concat(periods[period]).to_csv(out / f"paired_{suffix}.csv", index=False)
    pd.concat(episodes).to_parquet(out / "origins.parquet", index=False)
