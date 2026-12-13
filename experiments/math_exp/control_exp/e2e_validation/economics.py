"""Offline five-block counterfactual accounting and validation-only policy comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..end_to_end.study import persist, support_bounds

OUT = Path("outputs/control_exp/e2e_validation/economics")
SEED = 20261211
MONEY_SCALE = 1e9
METRICS = [
    "objective",
    "paid",
    "inclusion",
    "base_paid",
    "priority_paid",
    "penalty",
    "pending",
    "no_submit",
]
SCENARIOS = {
    # scenario: (external evaluator, common-rank stress, reset hash clock on a raise, penalty)
    "original": ("original", False, False, 4),
    "original_rank": ("original", True, False, 4),
    "improved": ("improved", False, False, 4),
    "improved_fixed_tape": ("improved", False, False, 4),
    "improved_alternate": ("alternate", False, False, 4),
    "improved_rank": ("improved", True, False, 4),
    "improved_age_reset": ("improved", False, True, 4),
    "improved_m3": ("improved", False, False, 3),
    "improved_m5": ("improved", False, False, 5),
}


def outcome(p, rank=False):
    """First-hit masses and probability of reaching each step, integrating exactly."""
    if p.ndim != 2 or p.shape[1] != 5 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected five finite probabilities in [0,1] per origin")
    if rank:
        cumulative = np.maximum.accumulate(p, axis=1)
        return np.diff(cumulative, prepend=0, axis=1), 1 - np.column_stack(
            (np.zeros(len(p)), cumulative[:, :-1])
        )
    reach = np.cumprod(np.column_stack((np.ones(len(p)), 1 - p[:, :-1])), axis=1)
    return reach * p, reach


def episode_table(
    env,
    origins,
    common,
    fees,
    times,
    plan,
    penalty,
    name,
    rank,
    reset,
    with_bounds,
    can_include=None,
):
    p, supported = env.hazards(origins, plan, age_reset=reset)
    if can_include is not None:
        p = np.where(can_include, p, 0)
        supported = supported | ~can_include
    mass, reach = outcome(p, rank)
    active = plan >= 0
    if np.any((p > 0) & ~active) or (np.diff(plan, axis=1) < 0).any() or np.any(plan > penalty):
        raise ValueError("Invalid execution or nonpersistent plan")
    first = np.where(active.any(axis=1), 1 + np.argmax(active, axis=1), 0)
    inc = mass.sum(axis=1)
    if np.any(inc > 1 + 1e-12):
        raise ValueError("Included more than once")
    tail = np.maximum(0, 1 - inc)
    base = (mass * fees).sum(axis=1) / MONEY_SCALE
    tip = (mass * np.maximum(plan, 0)).sum(axis=1) / MONEY_SCALE
    paid = base + tip
    charge = tail * (penalty / MONEY_SCALE)
    elapsed = (times[:, 1:] - times[:, [0]]) / 1000
    elapsed_submit = (
        times[:, 1:] - times[np.arange(len(times)), np.maximum(first - 1, 0), None]
    ) / 1000
    # Latency starts at the +1 s decision cutoff and ends at the child timestamp.
    latency = np.maximum(0, elapsed - 1)
    latency_submit = np.maximum(0, elapsed_submit - 1)
    # An unchanged factual hash alone cannot identify the effect of raising its bid.
    raised = np.zeros_like(active)
    raised[:, 1:] = (plan[:, 1:] > plan[:, :-1]) & active[:, :-1]
    ever_raised = np.maximum.accumulate(raised, axis=1)
    attempt = reach * active
    frame = pd.DataFrame(
        dict(
            origin=origins,
            day=common.day.to_numpy(),
            cutoff_ms=times[:, 0],
            policy=name,
            submit_step=first,
            no_submit=(first == 0).astype(float),
            pending=np.where(first > 0, tail, 0),
            inclusion=inc,
            base_paid=base,
            priority_paid=tip,
            paid=paid,
            penalty=charge,
            objective=paid + charge,
            mass_steps=mass @ np.arange(1, 6),
            mass_latency_sec=(mass * latency).sum(axis=1),
            mass_submit_latency_sec=(mass * latency_submit).sum(axis=1),
            attempt_mass=attempt.sum(axis=1),
            unsupported_attempt_mass=(attempt * ~supported).sum(axis=1),
            post_raise_attempt_mass=(attempt * ever_raised).sum(axis=1),
            regime_fullness=common.regime_fullness.to_numpy(),
            regime_base=common.regime_base.to_numpy(),
        )
    )
    for j in range(5):
        frame[f"q_{j + 1}"] = plan[:, j]
        frame[f"p_{j + 1}"] = p[:, j]
        frame[f"support_{j + 1}"] = supported[:, j]
        frame[f"inc_{j + 1}"] = mass[:, j]
    if with_bounds:
        physical = np.ones_like(active) if can_include is None else can_include
        boundaries = support_bounds(p, (supported & ~ever_raised) | ~physical, plan, fees, penalty)
        for col in boundaries:
            frame[col] = boundaries[col].to_numpy() / (
                1 if col.startswith("inclusion") else MONEY_SCALE
            )
        # With no response assumptions, any feasible step or the terminal can occur.
        bounds = support_bounds(p * 0, ~physical, plan, fees, penalty)
        for col in bounds:
            frame["unrestricted_" + col] = bounds[col].to_numpy() / (
                1 if col.startswith("inclusion") else MONEY_SCALE
            )
    if not np.allclose(frame.no_submit + frame.pending + frame.inclusion, 1):
        raise AssertionError("Terminal masses do not reconcile")
    return frame


def reduce_table(frame, keys):
    cols = METRICS + [
        "mass_steps",
        "mass_latency_sec",
        "mass_submit_latency_sec",
        "attempt_mass",
        "unsupported_attempt_mass",
        "post_raise_attempt_mass",
    ]
    bounds = [c for c in frame if c.endswith(("_lower", "_upper"))]
    grouped = frame.groupby(keys, observed=True)
    stats = grouped[cols + bounds].mean()
    stats["n"] = grouped.size()
    for col in [
        "paid",
        "base_paid",
        "priority_paid",
        "mass_steps",
        "mass_latency_sec",
        "mass_submit_latency_sec",
    ]:
        stats[col + "_if_included"] = stats[col] / stats.inclusion.replace(0, np.nan)
    for col in ["unsupported_attempt_mass", "post_raise_attempt_mass"]:
        stats[col + "_fraction"] = stats[col] / stats.attempt_mass.replace(0, np.nan)
    return stats.reset_index()


def freeze(validation):
    values = reduce_table(validation, ["policy"]).set_index("policy")
    family_choice, matched = {}, []
    for family, prefix in [("fixed", "fixed_"), ("rising", "rise_")]:
        names = [name for name in values.index if name.startswith(prefix)]
        if not names:
            raise ValueError(f"No {family} candidates")
        maxi = validation.groupby("policy").q_5.max()
        family_choice[family] = min(names, key=lambda n: (values.at[n, "objective"], maxi[n], n))
        for model in ["bellman_ar", "bellman_sequential"]:
            target = values.at[model, "inclusion"]
            candidates = []
            for left in names:
                for right in names:
                    lo, hi = values.at[left, "inclusion"], values.at[right, "inclusion"]
                    if lo == hi and abs(target - lo) < 1e-14:
                        candidates.append((0.0, left, left, 0.0))
                    elif lo <= target <= hi and hi > lo:
                        candidates.append((hi - lo, left, right, (target - lo) / (hi - lo)))
            best = min(candidates) if candidates else (None, None, None, None)
            matched.append(
                dict(
                    model=model,
                    family=family,
                    target=target,
                    validation_range=[
                        values.loc[names, "inclusion"].min(),
                        values.loc[names, "inclusion"].max(),
                    ],
                    left=best[1],
                    right=best[2],
                    weight=best[3],
                )
            )
    return dict(
        selected=family_choice,
        matching=matched,
        criterion="mean validation objective then max tip then name",
    )


def paired(frame, rules):
    """Bootstrap time blocks of paired sums and their origin counts."""
    lookup = {
        name: part.sort_values("origin").set_index("origin")
        for name, part in frame.groupby("policy")
    }
    ref = lookup["bellman_ar"]
    if any(not t.index.equals(ref.index) for t in lookup.values()):
        raise ValueError("The policy cohorts differ")
    selected = rules["selected"]
    comparisons = [
        (a, b)
        for a, b in [
            ("bellman_ar", "rolling_p50"),
            ("bellman_sequential", "rolling_p50"),
            ("immediate_p50", "rolling_p50"),
            ("immediate_p50", "rolling_origin_p50"),
            ("rolling_origin_p50", "rolling_p50"),
            ("bellman_ar", "immediate_p50"),
            ("diagnostic_schedule", "immediate_p50"),
            ("rolling_diagnostic_schedule", "rolling_p50"),
            ("diagnostic_schedule", "rolling_diagnostic_schedule"),
            ("bellman_ar", "diagnostic_schedule"),
            ("bellman_sequential", "diagnostic_schedule"),
            ("bellman_sequential", "bellman_ar"),
            ("bellman_ar_fine", "bellman_ar"),
            ("bellman_sequential_fine", "bellman_sequential"),
            ("bellman_ar_conditional_log", "bellman_ar"),
            ("bellman_sequential_conditional_log", "bellman_sequential"),
            ("rolling_visible_p50", "rolling_p50"),
        ]
        if a in lookup and b in lookup
    ]
    for model in ["bellman_ar", "bellman_sequential", "rolling_p50"]:
        comparisons += [(model, n) for n in selected.values() if n in lookup]
    deltas = {key: lookup[key[0]][METRICS] - lookup[key[1]][METRICS] for key in comparisons}
    for match in rules["matching"]:
        a, b, w = match["left"], match["right"], match["weight"]
        if a is None or a not in lookup or b not in lookup:
            continue
        model, family = match["model"], match["family"]
        comparator = (1 - w) * lookup[a][METRICS] + w * lookup[b][METRICS]
        deltas[(model, family + "_matched")] = lookup[model][METRICS] - comparator
    result = []
    rng = np.random.default_rng(SEED)
    for hours in (24, 3, 1):
        codes = ref.cutoff_ms.to_numpy() // (hours * 3_600_000)
        _, group = np.unique(codes, return_inverse=True)
        counts = np.bincount(group)
        draws = rng.multinomial(len(counts), np.ones(len(counts)) / len(counts), size=5000)
        weights = draws / (draws @ counts)[:, None]
        for (name, other), delta in deltas.items():
            totals = np.stack([np.bincount(group, weights=d) for d in delta.to_numpy().T], axis=1)
            lo, hi = np.quantile(weights @ totals, [0.025, 0.975], axis=0)
            for metric, mean, lower, upper in zip(METRICS, delta.mean(), lo, hi, strict=True):
                result.append(
                    dict(
                        policy=name,
                        comparator=other,
                        metric=metric,
                        delta=mean,
                        lower=lower,
                        upper=upper,
                        hours=hours,
                        clusters=len(counts),
                    )
                )
    return pd.DataFrame(result)


def contrast_bounds(frame):
    """Conservative outer bounds; identical full paths are the very same intervention."""
    if "objective_lower" not in frame:
        return pd.DataFrame()
    by_name = {n: g.set_index("origin").sort_index() for n, g in frame.groupby("policy")}
    ref = by_name["bellman_ar"]
    bids = [f"q_{j}" for j in range(1, 6)]
    records = []
    for name, other in by_name.items():
        identical = (ref[bids] == other[bids]).all(axis=1)
        for assumption in ["", "unrestricted_"]:
            for metric in ["objective", "paid", "inclusion"]:
                key = assumption + metric
                lo = (ref[key + "_lower"] - other[key + "_upper"]).mask(identical, 0)
                hi = (ref[key + "_upper"] - other[key + "_lower"]).mask(identical, 0)
                records.append(
                    dict(
                        policy="bellman_ar",
                        comparator=name,
                        metric=metric,
                        assumption=assumption or "conditional_on_supported_hazards",
                        identical_paths=int(identical.sum()),
                        lower=lo.mean(),
                        upper=hi.mean(),
                    )
                )
    return pd.DataFrame(records)


def frontier(summary):
    out = summary.copy()
    p, r = out.paid.to_numpy(), out.inclusion.to_numpy()
    dominates = (p[:, None] <= p) & (r[:, None] >= r) & ((p[:, None] < p) | (r[:, None] > r))
    out["nondominated"] = ~dominates.any(axis=0)
    return out


def run(split, scenario, pilot=False):
    from .policies import prepare

    variant, rank, reset, sigma = SCENARIOS[scenario]
    if variant == "original":
        from ..end_to_end.execution import load_environment
    else:
        from .survival import load_environment
    dest = OUT / ("pilot" if pilot else split)
    dest.mkdir(parents=True, exist_ok=True)
    rule_path = OUT / "validation/selection.json"
    if split == "test" and not rule_path.exists():
        raise ValueError("Validation selection required before running held-out replay")
    origins, common, blocks, plans, penalty = prepare(split, pilot, sigma)
    fees = np.column_stack([blocks.loc[origins + j, "next_base_wei"].to_numpy() for j in range(5)])
    if variant == "alternate":
        from .survival import MODELS

        selected = load_environment(Path.cwd()).variant
        (alternative,) = (m for m in MODELS if m != selected)
        env = load_environment(Path.cwd(), variant=alternative)
    else:
        env = load_environment(Path.cwd())
    can_include = None
    if scenario == "improved_fixed_tape":
        can_include = np.column_stack(
            [blocks.loc[origins + j, "gas_used"] >= 21_000 for j in range(1, 6)]
        )
    times = env.time[origins[:, None] - env.first + np.arange(6)]
    if not np.array_equal(times[:, 0], common.cutoff_ms):
        raise ValueError("Market clock and decision cutoff differ")
    data = pd.concat(
        [
            episode_table(
                env,
                origins,
                common,
                fees,
                times,
                plan,
                penalty,
                name,
                rank,
                reset,
                scenario == "improved",
                can_include,
            )
            for name, plan in plans.items()
        ],
        ignore_index=True,
    )
    persist(data, dest / (scenario + ".parquet"))
    summary = frontier(reduce_table(data, ["policy"]))
    summary.to_csv(dest / (scenario + "_summary.csv"), index=False)
    reduce_table(data, ["policy", "day"]).to_csv(dest / (scenario + "_daily.csv"), index=False)
    if scenario == "improved":
        for key in ["regime_fullness", "regime_base"]:
            reduce_table(data, ["policy", key]).to_csv(
                dest / (scenario + "_" + key + ".csv"), index=False
            )
        contrast_bounds(data).to_csv(dest / "identification.csv", index=False)
    if split == "validation" and not pilot and scenario == "improved":
        rule_path.write_text(json.dumps(freeze(data), indent=2) + "\n")
    if rule_path.exists() and not pilot:
        rules = json.loads(rule_path.read_text())
        paired(data, rules).to_csv(dest / (scenario + "_paired.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["validation", "test"])
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.split, args.scenario, args.pilot)
