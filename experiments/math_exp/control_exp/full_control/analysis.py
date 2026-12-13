"""Validation matching, time-block inference and per-origin economic reconciliation."""

from itertools import combinations

import numpy as np
import pandas as pd

from ..e2e_validation.economics import reduce_table

CANDIDATES = ("activity", "base")
PRIMARY = (*CANDIDATES, "rolling_p50", "rise_30_300m")
FAMILIES = {
    "base": ["base", "base_m3", "base_m5"],
    "rolling_p50": ["rolling_p50"],
    "rise_30_300m": ["rise_30_300m", "rise_3_30m", "rise_10_100m"],
}
PAIRS = [(arm, other) for arm in CANDIDATES for other in FAMILIES if other != arm]
Q = [f"q_{i}" for i in range(1, 6)]
PROB = [f"p_{i}" for i in range(1, 6)]
INC = [f"inc_{i}" for i in range(1, 6)]
VARS = ["paid", "inclusion", "mass_steps", "objective"]
METRICS = ["paid_if_included", "inclusion", "blocks_if_included", "paid", "objective"]


def match(values, target, members):
    for name in members:
        if abs(values[name] - target) <= 1e-12:
            return dict(left=name, right=name, weight=0.0, method="exact")
    options = []
    for a, b in combinations(members, 2):
        lo, hi = sorted((a, b), key=values.get)
        if values[lo] < target < values[hi]:
            gap = values[hi] - values[lo]
            options.append((gap, lo, hi, (target - values[lo]) / gap))
    if options:
        _, lo, hi, w = min(options)
        return dict(left=lo, right=hi, weight=w, method="bracket")
    nearest = min(members, key=lambda n: (abs(values[n] - target), n))
    if abs(values[nearest] - target) <= 0.001:
        return dict(left=nearest, right=nearest, weight=0.0, method="tolerance")
    return dict(left=None, right=None, weight=None, method="outside")


def freeze(frame):
    values = frame.loc[frame.evaluator == "history"].groupby("policy").inclusion.mean().to_dict()
    return [
        dict(
            candidate=a,
            comparator=b,
            target=values[a],
            available={n: values[n] for n in FAMILIES[b]},
            **match(values, values[a], FAMILIES[b]),
        )
        for a, b in PAIRS
    ]


def metrics(values, counts):
    paid, inc, steps, obj = values.T
    if np.any(inc <= 0):
        raise ValueError("No included mass for conditional contrast")
    return np.column_stack((paid / inc, inc / counts, steps / inc, paid / counts, obj / counts))


def paired(left, right, keys, records, daily):
    if not left.index.equals(right.index):
        raise ValueError("Unpaired origins")
    arrays = [d[VARS].to_numpy() for d in (left, right)]
    groups, ix = np.unique(left.cutoff_ms.to_numpy() // 10_800_000, return_inverse=True)
    draws = np.random.default_rng(20261212).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=5000
    )
    counts = np.bincount(ix)
    stats, boot = [], []
    for mat in arrays:
        sums = np.column_stack([np.bincount(ix, weights=v) for v in mat.T])
        stats.append(metrics(mat.sum(axis=0, keepdims=True), len(mat))[0])
        boot.append(metrics(draws @ sums, draws @ counts))
    diff = stats[0] - stats[1]
    lo, hi = np.quantile(boot[0] - boot[1], [0.025, 0.975], axis=0)
    comparable = bool(abs(diff[1]) <= 0.001 and abs(diff[2]) <= 0.25)
    for j, metric in enumerate(METRICS):
        # A mixture of controllers optimized under different M has no common J.
        if keys["kind"] == "matched" and metric == "objective":
            continue
        records.append(
            dict(
                **keys,
                metric=metric,
                n=len(left),
                clusters=len(groups),
                left=stats[0][j],
                right=stats[1][j],
                delta=diff[j],
                lower=lo[j],
                upper=hi[j],
                comparable=comparable,
            )
        )
    for day in left.day.unique():
        selected = left.day == day
        sides = [
            metrics(mat[selected].sum(axis=0, keepdims=True), selected.sum())[0] for mat in arrays
        ]
        for j, metric in enumerate(METRICS):
            if keys["kind"] == "matched" and metric == "objective":
                continue
            daily.append(
                dict(
                    **keys,
                    metric=metric,
                    day=day,
                    n=int(selected.sum()),
                    delta=sides[0][j] - sides[1][j],
                )
            )


def diagnostics(left, right, keys):
    from .replay import common_inclusions

    shared = common_inclusions(left.reset_index(), right.reset_index())
    both = shared.both_included.sum()
    diff = (left[Q] != right[Q]).any(axis=1)
    eq_p = (left[PROB] == right[PROB]).all(axis=1)
    if not np.all(eq_p[~diff]):
        raise AssertionError("Equal actions with different conditional hazards")
    # Exact additive attribution of the difference between two conditional means.
    contribution = left.paid / left.inclusion.sum() - right.paid / right.inclusion.sum()
    return dict(
        **keys,
        n=len(left),
        different_paths=diff.sum(),
        different_slots=(left[Q] != right[Q]).sum().sum(),
        different_paths_equal_hazards=(diff & eq_p).sum(),
        both_mass=both,
        left_paid_if_both=shared.left_paid_both.sum() / both if both else np.nan,
        right_paid_if_both=shared.right_paid_both.sum() / both if both else np.nan,
        delta_paid_if_included_from_different=contribution[diff].sum(),
        delta_paid_if_included_from_identical=contribution[~diff].sum(),
        delta_spend_per_origin_from_different=(left.paid - right.paid)[diff].sum() / len(left),
    )


def factual_coverage(frame, dest, predictions):
    """Match actual quotations to first-seen/pending observations on the same closed parent."""
    fields = ["parent_height", "q_wei", "population", "y", "y5"]
    fields += [f"{model}_{step}" for model in ("history", "frozen") for step in (1, 5)]
    facts = pd.read_parquet(predictions, columns=fields)
    calibration = []
    for pop, g in facts.groupby("population"):
        for step, field in [(1, "y"), (5, "y5")]:
            known = g[field].notna()
            y = g.loc[known, field].astype(float)
            for model in ("history", "frozen"):
                p = g[f"{model}_{step}"]
                loss = np.clip(p[known], 1e-12, 1 - 1e-12)
                calibration.append(
                    dict(
                        population=pop,
                        horizon=step,
                        evaluator="original" if model == "frozen" else model,
                        landmarks=len(g),
                        resolved=known.sum(),
                        factual_lower=y.sum() / len(g),
                        factual_upper=(y.sum() + (~known).sum()) / len(g),
                        predicted=p.mean(),
                        brier=((p[known] - y) ** 2).mean(),
                        logloss=-(y * np.log(loss) + (1 - y) * np.log1p(-loss)).mean(),
                    )
                )
    pd.DataFrame(calibration).to_csv(dest / "calibration.csv", index=False)
    rows = []
    by_population = {}
    for pop, factual in facts.groupby("population"):
        by_population[pop] = pd.MultiIndex.from_frame(factual[["parent_height", "q_wei"]]).unique()
    primary = frame[frame.policy.isin(PRIMARY) & (frame.evaluator == "history")]
    for name, part in primary.groupby("policy"):
        bids = part[Q].to_numpy()
        reach = np.ones(len(part))
        for j in range(5):
            active = bids[:, j] >= 0
            fresh = active if j == 0 else active & (bids[:, j - 1] < 0)
            for pop, use in [("fresh", fresh), ("pending", active & ~fresh)]:
                q = bids[use, j]
                keys = pd.MultiIndex.from_arrays([part.origin.to_numpy()[use] + j, q])
                found = keys.isin(by_population[pop])
                rows.append(
                    dict(
                        policy=name,
                        slot=j + 1,
                        population=pop,
                        opportunities=int(use.sum()),
                        exact_same_parent=int(found.sum()),
                        attempted_mass=reach[use].sum(),
                        exact_same_parent_mass=reach[use][found].sum(),
                        exact_price_any_parent=int(
                            np.isin(q, facts.loc[facts.population == pop, "q_wei"]).sum()
                        ),
                    )
                )
            reach = reach * (1 - part[PROB[j]].to_numpy())
    pd.DataFrame(rows).to_csv(dest / "factual_coverage.csv", index=False)


def analyze(frame, rules, dest):
    for level in ([], ["day"], ["regime_fullness"], ["regime_base"], ["price_band"]):
        keys = ["evaluator", "policy", *level]
        table = reduce_table(frame, keys)
        extras = (
            frame.groupby(keys, observed=True)
            .agg(
                included_mass=("inclusion", "sum"),
                fresh_mass=("fresh_attempt_mass", "sum"),
                pending_mass=("pending_attempt_mass", "sum"),
                unsupported_fresh_mass=("unsupported_fresh_mass", "sum"),
                unsupported_pending_mass=("unsupported_pending_mass", "sum"),
                blocks_to_inclusion_or_deadline=("blocks_to_inclusion_or_deadline", "mean"),
                accuracy_at_submit=("submit_hits_first_minimum", "mean"),
                expected_raises_per_origin=("replacement_mass", "mean"),
                mean_submit_slot_among_submitted=("submit_nonzero", "mean"),
                impossible_inclusion_mass=("impossible_mass", "sum"),
            )
            .reset_index()
        )
        item = level[0] if level else "frontier"
        report = table.merge(extras, on=keys, validate="one_to_one")
        if not level:
            report["on_empirical_frontier"] = False
            for _, rows in report[report.policy != "rolling_legacy_p50"].groupby("evaluator"):
                r, c = rows.inclusion.to_numpy(), rows.paid_if_included.to_numpy()
                dominated = (
                    (r[:, None] >= r) & (c[:, None] <= c) & ((r[:, None] > r) | (c[:, None] < c))
                )
                report.loc[rows.index, "on_empirical_frontier"] = ~dominated.any(axis=0)
        report.to_csv(dest / (item + ".csv"), index=False)
    records, daily, diagnostics_rows, frequencies = [], [], [], []
    delays = []
    for evaluator, group in frame.groupby("evaluator"):
        lookup = {
            name: part.set_index("origin").sort_index() for name, part in group.groupby("policy")
        }
        for label in ("m3", "m5"):
            a, b = (f"{arm}_{label}" for arm in CANDIDATES)
            keys = dict(evaluator=evaluator, candidate=a, comparator=b, kind="sensitivity")
            paired(lookup[a], lookup[b], keys, records, daily)
            diagnostics_rows.append(diagnostics(lookup[a], lookup[b], keys))
        for name in PRIMARY:
            part = lookup[name]
            path, mass = part[Q].to_numpy(), part[INC].to_numpy()
            reach = np.ones(len(part))
            for j in range(5):
                bids = path[:, j]
                submit = part.submit_step == j + 1
                increase = (
                    (bids > path[:, j - 1]) & (path[:, j - 1] >= 0)
                    if j
                    else np.zeros(len(bids), bool)
                )
                detail = pd.DataFrame(
                    dict(
                        q=bids,
                        reached=reach,
                        submitted=reach * submit,
                        raised=reach * increase,
                        included=mass[:, j],
                    )
                )
                delays.append(
                    dict(
                        evaluator=evaluator,
                        policy=name,
                        slot=j + 1,
                        n=len(part),
                        submit_paths=int(submit.sum()),
                        first_included_mass=mass[:, j].sum(),
                        fraction_of_included=mass[:, j].sum() / mass.sum(),
                        fraction_of_origins=mass[:, j].mean(),
                    )
                )
                by_q = detail.groupby("q").sum()
                by_q["survivor_paths"] = detail.q.value_counts()
                for q, row in by_q.iterrows():
                    frequencies.append(
                        dict(evaluator=evaluator, policy=name, slot=j + 1, q_wei=q, **row.to_dict())
                    )
                reach = reach - mass[:, j]
        for rule in rules:
            a, b = rule["candidate"], rule["comparator"]
            keys = dict(evaluator=evaluator, candidate=a, comparator=b, kind="direct")
            left, right = lookup[a], lookup[b]
            paired(left, right, keys, records, daily)
            diagnostics_rows.append(diagnostics(left, right, keys))
            if rule["left"] is not None:
                low, high = (lookup[rule[k]] for k in ("left", "right"))
                if not left.index.equals(low.index) or not low.index.equals(high.index):
                    raise ValueError("Mismatched mixture cohorts")
                w = rule["weight"]
                mixture = (1 - w) * low[VARS] + w * high[VARS]
                paired(left, mixture, dict(keys, kind="matched"), records, daily)
    for name, data in [
        ("delays", delays),
        ("paired", records),
        ("paired_daily", daily),
        ("common_inclusions", diagnostics_rows),
        ("actions", frequencies),
    ]:
        pd.DataFrame(data).to_csv(dest / (name + ".csv"), index=False)
