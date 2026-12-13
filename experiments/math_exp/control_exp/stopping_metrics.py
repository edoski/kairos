"""Score timing-only policies on identical five-block outcomes, after replay."""

from pathlib import Path

import numpy as np
import pandas as pd

from .paper_timing_cohort import paper_origins
from .paper_timing_metrics import _outcomes


# Day weights are shared by every policy evaluated on the same origin cohort.
def _draw_counts(n_days, span, resamples, seed):
    rng = np.random.default_rng(seed)
    if span == 1:
        return rng.multinomial(n_days, np.full(n_days, 1 / n_days), size=resamples)
    starts = rng.integers(0, n_days, size=(resamples, (n_days + span - 1) // span))
    days = ((starts[:, :, None] + np.arange(span)) % n_days).reshape(resamples, -1)[:, :n_days]
    ids = days + np.arange(resamples)[:, None] * n_days
    return np.bincount(ids.ravel(), minlength=resamples * n_days).reshape(resamples, n_days)


def _contrasts(keys):
    pairs = []
    for key in keys:
        law, policy = key
        if policy not in ("one_shot", "rolling", "bellman", "reissued_rolling"):
            continue
        references = [("kairos", "rolling")]
        if policy == "one_shot":
            references.append(("kairos", "one_shot"))
        if policy in ("rolling", "bellman"):
            references.append((law, "one_shot"))
        if policy in ("bellman", "reissued_rolling"):
            references.append((law, "rolling"))
        for ref in dict.fromkeys(references):
            if ref in keys and ref != key:
                pairs.append((key, ref))
    return pairs


def _paired(daily, resamples=5000, seed=2026):
    metrics = ["selected_wei", "regret_wei", "savings_pct", "over_optimum_pct", "accuracy_pct"]
    by_policy = {k: g.set_index("date").sort_index() for k, g in daily.groupby(["law", "policy"])}
    ref_days = next(iter(by_policy.values()))
    dates = ref_days.index
    if len(dates) < 3 or (pd.to_datetime(dates).to_series().diff().iloc[1:].dt.days != 1).any():
        raise ValueError("Il bootstrap richiede almeno tre giorni UTC consecutivi")
    n = ref_days.n.to_numpy()
    for group in by_policy.values():
        if not dates.equals(group.index) or not np.array_equal(n, group.n):
            raise ValueError("Le coppie devono usare le stesse origini di ogni giorno")
    records = []
    for cluster, span in (("day", 1), ("3day_circular", 3)):
        draws = _draw_counts(len(dates), span, resamples, seed) * n
        weights = draws / draws.sum(axis=1, keepdims=True)
        for (law, policy), (ref_law, ref_policy) in _contrasts(by_policy):
            differences = (
                by_policy[law, policy][metrics] - by_policy[ref_law, ref_policy][metrics]
            ).to_numpy()
            center = np.average(differences, weights=n, axis=0)
            lo, hi = np.quantile(weights @ differences, [0.025, 0.975], axis=0)
            for i, metric in enumerate(metrics):
                records.append(
                    dict(
                        law=law,
                        policy=policy,
                        reference_law=ref_law,
                        reference_policy=ref_policy,
                        metric=metric,
                        cluster=cluster,
                        delta=center[i],
                        lower=lo[i],
                        upper=hi[i],
                        n=n.sum(),
                        days=len(dates),
                        resamples=resamples,
                        seed=seed,
                    )
                )
    return pd.DataFrame(records)


def _levels(fees, seconds, bands, actions, expected):
    """`expected` is an origin-time forecast in wei of the cost of the whole rule."""
    days = seconds // 86400
    scores, daily, regimes = [], [], []
    for (law, policy), offsets in actions.items():
        offsets = np.asarray(offsets)
        truth, selected, savings, gap = _outcomes(fees, offsets)
        minimum = fees.min(axis=1)
        predicted = expected.get((law, policy))
        if predicted is None:
            predicted = np.full(len(fees), np.nan)
        else:
            predicted = np.asarray(predicted, dtype=float)
            if predicted.shape != (len(fees),) or np.any(np.isinf(predicted) | (predicted <= 0)):
                raise ValueError(f"Attesa per origine non valida per {law}, {policy}")
        values = pd.DataFrame(
            {
                "selected_wei": selected,
                "expected_wei": predicted,
                "immediate_wei": fees[:, 0],
                "oracle_wei": minimum,
                "regret_wei": selected - minimum,
                "over_optimum_pct": 100 * gap,
                "accuracy_pct": 100 * (truth + 1 == offsets),
                "savings_pct": 100 * savings,
                "mean_offset": offsets,
                **{f"offset_{j}_pct": 100 * (offsets == j) for j in range(1, 6)},
            }
        )
        overall = (
            values.mean().to_frame().T.assign(n=len(fees), expected_n=values.expected_wei.count())
        )
        for dest, group, label in ((daily, days, "date"), (regimes, bands, "band")):
            grouped = values.groupby(group, sort=True)
            summary = grouped.mean().assign(
                n=grouped.size(), expected_n=grouped.expected_wei.count()
            )
            if label == "date":
                summary.index = pd.to_datetime(summary.index, unit="D", utc=True).strftime(
                    "%Y-%m-%d"
                )
            dest.append(summary.rename_axis(label).reset_index().assign(law=law, policy=policy))
        scores.append(overall.assign(law=law, policy=policy))
    result = []
    for frames in (scores, daily, regimes):
        table = pd.concat(frames, ignore_index=True)
        for name in ("selected", "expected", "regret"):
            table[f"{name}_gwei"] = table[f"{name}_wei"] / 1e9
        result.append(table)
    return result


def _price_contributions(fees, train_next, actions):
    """Decompose candidate-minus-reference gaps by training quartiles of the known next fee."""
    cuts = np.quantile(train_next, [0.25, 0.5, 0.75])
    band = np.searchsorted(cuts, fees[:, 0], side="left")
    rows = np.arange(len(fees))
    sizes = np.bincount(band, minlength=4)
    frames = []
    for key, ref in _contrasts(actions):
        if key[1] != "bellman" or ref[1] != "rolling":
            continue
        candidate = fees[rows, np.asarray(actions[key]) - 1].astype(np.int64)
        reference = fees[rows, np.asarray(actions[ref]) - 1].astype(np.int64)
        delta = candidate - reference
        sums = np.bincount(band, weights=delta, minlength=4)
        points = np.bincount(band, weights=-100 * (delta / fees[:, 0]), minlength=4)
        frame = pd.DataFrame(
            {
                "law": key[0],
                "policy": key[1],
                "reference_law": ref[0],
                "reference_policy": ref[1],
                "price_quartile": np.arange(1, 5),
                "n": sizes,
                "q25_train_wei": cuts[0],
                "q50_train_wei": cuts[1],
                "q75_train_wei": cuts[2],
                "delta_selected_wei": np.divide(
                    sums, sizes, out=np.full(4, np.nan), where=sizes > 0
                ),
                "delta_savings_pp": np.divide(
                    points, sizes, out=np.full(4, np.nan), where=sizes > 0
                ),
                "contribution_selected_wei": sums / len(fees),
                "contribution_savings_pp": points / len(fees),
            }
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def write_metrics(out, blocks, origins, role, actions, expected=None):
    """Write aggregate, daily, training-defined regimes and paired day-block CIs.

    Action arrays must follow `origins` and use offsets 1–5. Missing model-side
    forecasts stay NA, e.g. the paper classifier only emits scores for the offsets.
    """
    origins = np.asarray(origins)
    if origins.ndim != 1 or not origins.size or origins.dtype.kind not in "iu":
        raise ValueError("Indici delle origini non validi")
    if origins.min() < 0 or origins.max() + 5 >= len(blocks) or np.any(np.diff(origins) <= 0):
        raise ValueError("Serve una sequenza crescente di origini con cinque esiti")
    x = 2 * (blocks.gas_used / blocks.gas_limit).to_numpy()
    training = paper_origins(blocks, "training")[::3]
    cuts = np.quantile(x[training], [1 / 3, 2 / 3])
    if not 0 <= cuts[0] < cuts[1] <= 2 or not np.isfinite(x[origins]).all():
        raise ValueError("Terzili di training o fullness del parent non validi")
    bands = np.array(["bassa", "media", "alta"])[np.searchsorted(cuts, x[origins], side="left")]
    fees = blocks.base_fee_per_gas.to_numpy()[origins[:, None] + np.arange(1, 6)]
    seconds = blocks.timestamp.to_numpy()[origins]
    actions = dict(actions)
    actions[("reference", "immediate")] = np.ones(len(fees), dtype="uint8")
    actions[("reference", "oracle")] = fees.argmin(axis=1) + 1
    expected = dict(expected or {})
    expected[("reference", "immediate")] = fees[:, 0]
    scores, daily, regimes = _levels(fees, seconds, bands, actions, expected)
    regimes = regimes.assign(q1_train=cuts[0], q2_train=cuts[1])
    paired = _paired(daily)
    prices = _price_contributions(fees, blocks.base_fee_per_gas.to_numpy()[training + 1], actions)
    tables = dict(
        scores=scores, daily=daily, regimes=regimes, paired=paired, price_contributions=prices
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.insert(0, "role", role)
        table.to_csv(out / f"{name}_{role}.csv", index=False)
    return tables
