"""Paired inference and exact tipping points for mixtures of execution laws."""

import numpy as np
import pandas as pd
from numpy.polynomial import Polynomial

# Additive columns are combined before forming any conditional ratio.
FIELDS = ["inclusion", "paid", "mass_steps", "mass_seconds", "wait", "penalty", "objective"]
METRICS = {
    "inclusion": ("inclusion", None),
    "cost_per_included": ("paid", "inclusion"),
    "spend_per_origin": ("paid", None),
    "blocks_per_included": ("mass_steps", "inclusion"),
    "seconds_per_included": ("mass_seconds", "inclusion"),
    "blocks_or_deadline": ("wait", None),
    "penalty": ("penalty", None),
    "objective": ("objective", None),
}


def statistics(values, counts):
    return np.column_stack(
        [
            values[:, FIELDS.index(num)] / (values[:, FIELDS.index(den)] if den else counts)
            for num, den in METRICS.values()
        ]
    )


def compare(frames, scenario):
    """Same time blocks and draws for every policy. Also retain both daily contrasts."""
    base = frames["base"]
    block, ix = np.unique(base.cutoff_ms.to_numpy() // 10_800_000, return_inverse=True)
    counts = np.bincount(ix)
    draws = np.random.default_rng(20261212).multinomial(
        len(block), np.full(len(block), 1 / len(block)), size=5000
    )
    periods = {"all": np.ones(len(base), bool)}
    periods.update({day: base.day.eq(day).to_numpy() for day in base.day.unique()})
    absolute, contrasts, levels, boot = [], [], {}, {}
    for name, frame in frames.items():
        if not base.index.equals(frame.index) or not frame.cutoff_ms.equals(base.cutoff_ms):
            raise ValueError(f"Unpaired origins for {name}")
        values = frame[FIELDS].to_numpy()
        sums = np.column_stack([np.bincount(ix, weights=field) for field in values.T])
        boot[name] = statistics(draws @ sums, draws @ counts)
        for period, mask in periods.items():
            score = statistics(values[mask].sum(axis=0, keepdims=True), mask.sum())[0]
            levels[period, name] = score
            absolute.append(
                dict(
                    scenario=scenario,
                    policy=name,
                    period=period,
                    n=mask.sum(),
                    **dict(zip(METRICS, score, strict=True)),
                )
            )
    for name in frames:
        if name == "base":
            continue
        limits = np.quantile(boot["base"] - boot[name], [0.025, 0.975], axis=0)
        for period, mask in periods.items():
            delta = levels[period, "base"] - levels[period, name]
            comparable = abs(delta[0]) <= 0.001 and abs(delta[3]) <= 0.25
            for k, metric in enumerate(METRICS):
                contrasts.append(
                    dict(
                        scenario=scenario,
                        comparator=name,
                        period=period,
                        n=mask.sum(),
                        metric=metric,
                        delta=delta[k],
                        comparable=comparable,
                        clusters=len(np.unique(ix[mask])),
                        lower=limits[0, k] if period == "all" else np.nan,
                        upper=limits[1, k] if period == "all" else np.nan,
                    )
                )
    return absolute, contrasts


def tipping(curves):
    """Compute intersections of ratios of two affine means, including service tolerances."""

    def ratio(first, last, name, metric):
        num, den = METRICS[metric]

        def linear(field):
            a, b = first[name][field], last[name][field]
            return Polynomial([a, b - a])

        return linear(num), linear(den) if den else Polynomial([1])

    rows, intervals = [], []
    baseline = curves["instant"]
    for end, curve in curves.items():
        if end == "instant":
            continue
        for arm in sorted(curve.keys() - {"base"}):
            crosses = []
            polynomials = {}
            thresholds = {
                "objective": [0],
                "cost_per_included": [0],
                "inclusion": [-0.001, 0.001],
                "blocks_per_included": [-0.25, 0.25],
            }
            for metric, tolerances in thresholds.items():
                ln, ld = ratio(baseline, curve, "base", metric)
                rn, rd = ratio(baseline, curve, arm, metric)
                numer, denom = ln * rd - rn * ld, ld * rd
                polynomials[metric] = (numer, denom)
                for tolerance in tolerances:
                    poly = numer - tolerance * denom
                    if np.all(np.abs(poly.coef) < 1e-14):
                        roots, status = [], "equal_everywhere"
                    else:
                        roots = sorted(
                            {
                                float(np.clip(x.real, 0.0, 1.0))
                                for x in poly.trim(tol=1e-14).roots()
                                if abs(x.imag) < 1e-8 and -1e-10 <= x.real <= 1 + 1e-10
                            }
                        )
                        status = "crossing" if roots else "no_crossing"
                    for root in roots or [np.nan]:
                        rows.append(
                            dict(
                                scenario=end,
                                comparator=arm,
                                metric=metric,
                                level=tolerance,
                                exposure=root,
                                status=status,
                                delta_at_0=numer(0) / denom(0),
                                delta_at_1=numer(1) / denom(1),
                            )
                        )
                    crosses.extend(roots)
            edges = sorted({0.0, 1.0, *crosses})
            for a, b in zip(edges[:-1], edges[1:], strict=True):
                mid = (a + b) / 2
                delta = {k: num(mid) / den(mid) for k, (num, den) in polynomials.items()}
                intervals.append(
                    dict(
                        scenario=end,
                        comparator=arm,
                        start=a,
                        end=b,
                        comparable=abs(delta["inclusion"]) <= 0.001
                        and abs(delta["blocks_per_included"]) <= 0.25,
                        bellman_lower_cost=delta["cost_per_included"] < 0,
                        bellman_lower_objective=delta["objective"] < 0,
                    )
                )
    return pd.DataFrame(rows), pd.DataFrame(intervals)
