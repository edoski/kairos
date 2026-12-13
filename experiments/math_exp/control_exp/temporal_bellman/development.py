"""Descriptive paired comparison of the nominated temporal rule vs its matched MLP."""

import json

import numpy as np
import pandas as pd

from ..distributional_bellman.combination import immediate
from ..paper_ml_paths import fee_paths
from ..stopping_metrics import _draw_counts
from . import data
from .evaluation import _regimes
from .selection import _publish


def paired_costs(
    fees,
    seconds,
    temporal,
    mlp,
    *,
    price_cuts,
    fullness,
    fullness_cuts,
    candidate,
    reference,
    seed=2026,
    resamples=5000,
):
    """Integer wei/gas on every matched origin. Negative differences favor the nominee."""
    fees, seconds = np.asarray(fees), np.asarray(seconds)
    if (
        fees.ndim != 2
        or fees.shape[1] != 5
        or fees.dtype.kind not in "iu"
        or not len(fees)
        or np.any(fees <= 0)
        or fees.max() > np.iinfo("i8").max
        or seconds.shape != (len(fees),)
        or seconds.dtype.kind not in "iu"
        or np.any(np.diff(seconds.astype("int64")) <= 0)
    ):
        raise ValueError("Expected five integer fee outcomes with increasing UTC timestamps")
    fees = fees.astype("int64", copy=False)
    offsets = {key: np.asarray(o) for key, o in [("temporal", temporal), ("mlp", mlp)]}
    for action in offsets.values():
        if (
            action.shape != (len(fees),)
            or action.dtype.kind not in "iu"
            or ((action < 1) | (action > 5)).any()
        ):
            raise ValueError("Expected a one-based action within the deadline for every origin")
    temporal_cost, mlp_cost = [
        fees[np.arange(len(fees)), off.astype("int64") - 1] for off in offsets.values()
    ]
    delta = temporal_cost - mlp_cost
    day, ids, n = np.unique(seconds // 86400, return_inverse=True, return_counts=True)
    if len(day) < 3 or (np.diff(day) != 1).any():
        raise ValueError("Paired bootstrap requires three or more consecutive UTC days")
    daily = (
        pd.DataFrame(
            dict(
                day=ids,
                candidate_cost_wei=temporal_cost,
                reference_cost_wei=mlp_cost,
                delta_wei=delta,
            )
        )
        .groupby("day")
        .sum()
    )
    delta_sums = daily.delta_wei.to_numpy()
    np.testing.assert_array_equal(delta_sums, daily.candidate_cost_wei - daily.reference_cost_wei)
    date = pd.to_datetime(day, unit="D", utc=True).strftime("%Y-%m-%d")
    daily = daily.div(n, axis=0).assign(date_utc=date, n=n, contribution_wei=delta_sums / len(fees))
    base = dict(
        n=len(fees),
        days=len(n),
        candidate_cost_wei=temporal_cost.mean(),
        reference_cost_wei=mlp_cost.mean(),
        delta_wei=delta.mean(),
        fewer_cost_days=int((delta_sums < 0).sum()),
        higher_cost_days=int((delta_sums > 0).sum()),
        equal_days=int((delta_sums == 0).sum()),
        different_offset_n=int(np.sum(offsets["temporal"] != offsets["mlp"])),
    )
    for key, mask in [("favorable", delta < 0), ("equal", delta == 0), ("unfavorable", delta > 0)]:
        base[f"{key}_n"] = int(mask.sum())
        base[f"{key}_mean_delta_wei"] = delta[mask].mean() if mask.any() else np.nan
        base[f"{key}_contribution_wei"] = delta[mask].sum() / len(fees)
    intervals = []
    for span in (1, 3):
        draws = _draw_counts(len(n), span, resamples, seed)
        values = (draws @ delta_sums) / (draws @ n)
        lo, hi = np.quantile(values, [0.025, 0.975])
        intervals.append(
            dict(
                **base,
                span_days=span,
                lower_wei=lo,
                upper_wei=hi,
                confidence=0.95,
                resamples=resamples,
                seed=seed,
            )
        )
    regimes = _regimes(fees, seconds, offsets, fullness, price_cuts, fullness_cuts, resamples, seed)
    return {
        key: frame.assign(candidate=candidate, reference=reference)
        for key, frame in dict(
            paired=pd.DataFrame(intervals), paired_daily=daily, paired_regimes=regimes
        ).items()
    }


def margin_changes(temporal, mlp):
    """Forced arrival uses matched origins; 'reached' is each policy's own visited population."""
    keys = ["opportunity", "population", "grouping", "group"]
    cols = [
        "n",
        "stop_n",
        "costly_wait_n",
        "predicted_margin_wei",
        "realized_margin_wei",
        "bias_realized_wei",
        "rmse_realized_wei",
        "wait_loss_per_visit_wei",
        "wait_loss_if_costly_wei",
        "costly_fraction_of_wait",
        "stop_loss_per_visit_wei",
        "stop_loss_if_costly_wei",
    ]
    selected = []
    for frame in (temporal, mlp):
        selected.append(
            frame[frame.grouping.isin(["overall", "initial_price_quartile"])][keys + cols]
        )
    both = selected[0].merge(
        selected[1],
        how="outer",
        on=keys,
        suffixes=("_candidate", "_reference"),
        validate="one_to_one",
    )
    all_visits = both[both.population == "all"]
    np.testing.assert_array_equal(all_visits.n_candidate, all_visits.n_reference)
    for col in cols:
        both[f"delta_{col}"] = both[f"{col}_candidate"] - both[f"{col}_reference"]
    return both


def run():
    nominee_file = data.OUTPUT / "nomination.json"
    nomination = json.loads(nominee_file.read_bytes())
    for name, key in [
        ("lag_gate.json", "lag_gate_sha256"),
        ("ranking.csv", "ranking_sha256"),
        ("preregistration.json", "preregistration_sha256"),
    ]:
        if data.digest(data.OUTPUT / name) != nomination[key]:
            raise ValueError(f"Nomination input changed: {name}")
    settings = json.loads((data.OUTPUT / "preregistration.json").read_bytes())
    candidate, reference = nomination["winner"], f"mlp_g{nomination['n1']}"
    if candidate != f"{nomination['model']}_g{nomination['n1']}":
        raise ValueError("Malformed nominee identity")
    blocks = data.read_role("training")
    train, ev = data.folds(blocks)["development"]
    heights = blocks.block_number.to_numpy()[ev]
    seconds = blocks.timestamp.to_numpy()[ev]
    fees = fee_paths(blocks, ev)
    np.testing.assert_array_equal(fees[:, 0], immediate(blocks, ev))
    price_cuts = np.quantile(immediate(blocks, train), [0.25, 0.5, 0.75])
    fullness = 2 * (blocks.gas_used.to_numpy() / blocks.gas_limit.to_numpy())
    fullness_cuts = np.quantile(fullness[train], [1 / 3, 2 / 3])
    dest = data.OUTPUT / "results/development"
    actions, margins = [], []
    for name in (candidate, reference):
        score = json.loads((dest / name / "score.json").read_bytes())
        path = dest / name / "actions.parquet"
        if (
            score["split"] != "development"
            or f"{score['model']}_g{score['n1']}" != name
            or score["fit_last_height"] != blocks.block_number.iloc[train[-1]]
            or score["fit_n"] != len(train)
            or score["n"] != len(ev)
            or score["first_height"] != heights[0]
            or score["last_height"] != heights[-1]
            or score["actions_sha256"] != data.digest(path)
        ):
            raise ValueError(f"Changed development action receipt or cohort: {name}")
        action = pd.read_parquet(path, columns=["parent_height", "offset", "root_margin_wei"])
        np.testing.assert_array_equal(action.parent_height, heights)
        chosen = action.offset.to_numpy()
        if chosen.dtype.kind not in "iu" or np.any((chosen < 1) | (chosen > 5)):
            raise ValueError("Invalid saved action")
        np.testing.assert_equal(
            fees[np.arange(len(fees)), chosen.astype(int) - 1].sum(), score["cost_sum_wei"]
        )
        actions.append(chosen)
        margin = pd.read_csv(dest / name / "margins.csv")
        root = margin.query(
            "opportunity == 1 and population == 'all' and grouping == 'overall'"
        ).iloc[0]
        np.testing.assert_equal(root.n, len(ev))
        np.testing.assert_allclose(
            root.predicted_margin_wei, action.root_margin_wei.mean(), rtol=1e-12, atol=1e-6
        )
        margins.append(margin)
    tables = paired_costs(
        fees,
        seconds,
        *actions,
        price_cuts=price_cuts,
        fullness=fullness[ev],
        fullness_cuts=fullness_cuts,
        candidate=candidate,
        reference=reference,
        seed=settings["seed"],
        resamples=settings["bootstrap_draws"],
    )
    tables["paired_margins"] = margin_changes(*margins).assign(
        candidate=candidate, reference=reference
    )
    for key, table in tables.items():
        _publish(dest / f"{key}.csv", table.to_csv(index=False).encode())
    return tables


if __name__ == "__main__":
    print(run()["paired"].to_string(index=False))
