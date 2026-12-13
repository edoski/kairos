"""Score frozen, matched one-based timing decisions; all fee paths are evaluation outcomes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..continuation_bellman.evaluation import evaluate
from ..continuation_bellman.study import OUT as FVI_DIRECTORY
from ..continuation_bellman.study import sha
from ..paper_timing_cohort import PAPER_WINDOWS
from ..stopping_metrics import _draw_counts

FEE_COLUMNS = [f"base_plus_{i}_wei" for i in range(1, 6)]
REFERENCE_LEVELS = {
    # Mwei/gas, percent of first exact path minima; published rounded values.
    "kairos": (175.830759, 42.471),
    "sequential32": (175.846203, 43.624),
    "refined64": (175.845998, 43.601),
    "continuation": (175.932002, 43.260),
}


def _regimes(fees, timestamps, offsets, parent_fullness, price_cuts, fullness_cuts, draws, seed):
    fullness = np.asarray(parent_fullness, dtype=np.float64)
    cuts = np.asarray(fullness_cuts, dtype=np.float64)
    if (
        fullness.shape != (len(fees),)
        or cuts.shape != (2,)
        or not np.isfinite(fullness).all()
        or not np.isfinite(cuts).all()
        or np.any((fullness < 0) | (fullness > 2))
        or not (0 <= cuts[0] <= cuts[1] <= 2)
    ):
        raise ValueError("Expected physical parent fullness and two ordered training terciles")
    days, ids = np.unique(timestamps // 86400, return_inverse=True)
    boots = {s: _draw_counts(len(days), s, draws, seed) for s in (1, 3)}
    masks = {
        "price_quartile": 1 + np.searchsorted(price_cuts, fees[:, 0], side="left"),
        "fullness_tercile": 1 + np.searchsorted(cuts, fullness, side="left"),
        "week": 1 + (timestamps // 86400 - days[0]) // 7,
    }
    rows = np.arange(len(fees))
    cost = {key: fees[rows, np.asarray(code, dtype=np.int64) - 1] for key, code in offsets.items()}
    result = []
    for grouping, groups in masks.items():
        for group in np.unique(groups):
            pos = np.flatnonzero(groups == group)
            n = len(pos)
            day = ids[pos]
            counts = np.bincount(day, minlength=len(days))
            for ref in offsets:
                if ref == "temporal":
                    continue
                delta = cost["temporal"][pos] - cost[ref][pos]
                daily = np.bincount(day, weights=delta, minlength=len(days))
                base = dict(
                    grouping=grouping,
                    group=int(group),
                    candidate="temporal",
                    reference=ref,
                    n=n,
                    days=int((counts > 0).sum()),
                    temporal_cost_wei=cost["temporal"][pos].mean(),
                    reference_cost_wei=cost[ref][pos].mean(),
                    delta_wei=delta.mean(),
                    contribution_wei=delta.sum(dtype=np.float64) / len(fees),
                    favorable_n=int((delta < 0).sum()),
                    unfavorable_n=int((delta > 0).sum()),
                    equal_n=int((delta == 0).sum()),
                )
                for kind, selected in [("favorable", delta < 0), ("unfavorable", delta > 0)]:
                    base[f"mean_{kind}_delta_wei"] = (
                        delta[selected].mean() if selected.any() else np.nan
                    )
                for span, samples in boots.items():
                    sampled_n = samples @ counts
                    valid = sampled_n > 0
                    ratios = (samples[valid] @ daily) / sampled_n[valid]
                    if len(ratios):
                        lower, upper = np.quantile(ratios, [0.025, 0.975])
                    else:
                        lower = upper = np.nan
                    base.update(
                        {
                            f"lower_{span}d_wei": lower,
                            f"upper_{span}d_wei": upper,
                            f"draws_{span}d": int(valid.sum()),
                        }
                    )
                result.append(base)
    return pd.DataFrame(result)


def score_matched(
    frame, parent_fullness, *, price_cuts, fullness_cuts, tail_cuts=None, resamples=5000, seed=2026
):
    """Frame contains identifiers, integer fees and the five action arrays."""
    fees = frame[FEE_COLUMNS].to_numpy()
    when = frame.timestamp_utc_s.to_numpy()
    offsets = {key: frame[key].to_numpy() for key in ("temporal", *REFERENCE_LEVELS)}
    tables = evaluate(
        fees,
        when,
        offsets,
        price_cuts,
        candidate="temporal",
        tail_cuts=tail_cuts,
        resamples=resamples,
        seed=seed,
    )
    tables["regimes"] = _regimes(
        fees.astype(np.int64, copy=False),
        when,
        offsets,
        parent_fullness,
        price_cuts,
        fullness_cuts,
        resamples,
        seed,
    )
    return tables


def score_historical(
    heights,
    timestamps,
    fees,
    offsets,
    parent_fullness,
    *,
    price_cuts,
    fullness_cuts,
    freeze,
    tail_cuts=None,
):
    """Load archived actions only after freeze and verify origin-by-origin identity."""
    from .study import OUT, verify

    if Path(freeze).resolve() != (OUT / "freeze.json").resolve() or not Path(freeze).is_file():
        raise ValueError("The study's completed freeze is required before historical scoring")
    lock = verify()
    if not lock.get("winner") or not lock.get("sha256"):
        raise ValueError("Freeze with selected and checksummed winner required")
    first, last = PAPER_WINDOWS["testing"]
    np.testing.assert_array_equal(heights, np.arange(first, last + 1))
    if np.shape(offsets) != np.shape(heights) or np.shape(parent_fullness) != np.shape(heights):
        raise ValueError("Expected one temporal decision and one parent fullness per origin")
    receipt = json.loads((FVI_DIRECTORY / "replay.json").read_text())
    path = FVI_DIRECTORY / "decisions_testing.parquet"
    if (
        sha(path) != receipt["outputs"][path.name]
        or sha(FVI_DIRECTORY / "freeze.json") != receipt["freeze_sha256"]
    ):
        raise ValueError("Archived FVI replay integrity failure")
    frame = pd.read_parquet(
        path, columns=["parent_height", "timestamp_utc_s", *REFERENCE_LEVELS, *FEE_COLUMNS]
    )
    np.testing.assert_array_equal(frame.parent_height, heights)
    np.testing.assert_array_equal(frame.timestamp_utc_s, timestamps)
    np.testing.assert_array_equal(frame[FEE_COLUMNS].to_numpy(), fees)
    frame["temporal"] = np.asarray(offsets)
    frame["parent_fullness"] = np.asarray(parent_fullness)
    tables = score_matched(
        frame,
        parent_fullness,
        price_cuts=price_cuts,
        fullness_cuts=fullness_cuts,
        tail_cuts=tail_cuts,
    )
    scores = tables["scores"].set_index("law")
    for key, (cost, accuracy) in REFERENCE_LEVELS.items():
        if (
            abs(scores.loc[key, "selected_wei"] / 1e6 - cost) > 0.00000051
            or abs(scores.loc[key, "accuracy_pct"] - accuracy) > 0.00051
        ):
            raise ValueError(f"Archived action-level baseline mismatch for {key}")
    return frame, tables
