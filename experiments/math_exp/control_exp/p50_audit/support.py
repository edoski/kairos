"""Empirical tip coverage of the frozen internal curve and fresh, no-rival evaluator."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..e2e_validation import survival
from ..end_to_end import bellman
from ..version_validation import replay

ROOT = bellman.ROOT
PILOT = bellman.PILOT / "phase7_3"
SURVIVAL = ROOT / survival.OUT
BLOCKS = bellman.OUTPUT / "cohort/blocks.parquet"
INPUTS = (
    PILOT / "critical_candidate_models.json",
    PILOT / "critical_tip_bands.csv",
    PILOT / "critical_kernel_metadata.json",
    PILOT / "critical_zero_predictions.csv",
    ROOT / survival.LANDMARKS,
    SURVIVAL / "surface.parquet",
    SURVIVAL / "selection.json",
    BLOCKS,
    bellman.OUTPUT / "execution/configuration.json",
    bellman.OUTPUT / "execution/hazard_surface.parquet",
)
FILES = ("support_priority_log.csv", "support_history_cells.csv", "support_history.csv")
BANDS = np.array(
    ["zero", "(0,1k]", "(1k,100k]", "(100k,1M]", "(1M,10M]", "(10M,100M]", "(100M,1G]", ">1G"]
)


def band(q_wei):
    """Right-closed history bands. Input must exclude waiting slots."""
    q = np.asarray(q_wei)
    if not np.isfinite(q).all() or (q < 0).any() or (q != np.floor(q)).any():
        raise ValueError("Expected nonnegative integer tips in wei/gas")
    return np.searchsorted(survival.Q, q)


def internal():
    fit = bellman.read_config(PILOT / "critical_candidate_models.json")
    limits = bellman.read_config(PILOT / "critical_kernel_metadata.json")
    data = pd.read_csv(PILOT / "critical_tip_bands.csv")
    model = fit["models"]["priority_log"]
    assert model["features"] == ["log_q"] and fit["log_q"] == "log1p(q_wei / 1)"
    for role, part in data.groupby("role"):
        np.testing.assert_array_equal(part.tip_band, BANDS)
        assert part.rows.sum() == fit["training_rows" if role == "train" else "validation_rows"]
    lo, hi = limits["train_min"]["q_wei"], limits["train_max"]["q_wei"]
    assert lo == 0 and hi > survival.Q[-1]
    data["band_lo_wei"] = np.tile(np.r_[lo, survival.Q + 1], 2)
    data["band_hi_wei"] = np.tile(np.r_[survival.Q, np.nan], 2)
    data["train_min_wei"], data["train_max_wei"] = lo, hi
    data["p_at_band_lo"] = bellman.inclusion(data.band_lo_wei.to_numpy(), 0, 0, 0, model)
    check = pd.read_csv(PILOT / "critical_zero_predictions.csv").set_index("model")
    np.testing.assert_allclose(
        data.p_at_band_lo.iloc[0], check.at["priority_log", "mean"], rtol=1e-12
    )
    return data


def history():
    blocks = pd.read_parquet(BLOCKS).set_index("parent_height")
    assert blocks.index.is_unique and blocks.day.between("2026-07-06", "2026-07-21").all()
    env = replay.environments(blocks)["history"]
    frame = pd.read_parquet(
        ROOT / survival.LANDMARKS,
        filters=[
            ("day", ">=", "2026-07-06"),
            ("day", "<=", "2026-07-21"),
            ("population", "==", "fresh"),
            ("prior_alternatives", "==", 0),
            ("common_economic_origin", "==", True),
            ("wide_cap", "==", True),
        ],
        columns=[
            "parent_height",
            "group",
            "split",
            "day",
            "q_wei",
            "age_ms",
            "lag_ms",
            "population",
            "prior_alternatives",
            "known_through",
            "event_step",
            "y",
            "y5",
        ],
    )
    assert frame.age_ms.eq(0).all() and frame.lag_ms.between(1, 1000).all()
    parent = blocks.loc[frame.parent_height]
    np.testing.assert_array_equal(parent.split, frame.split)
    np.testing.assert_array_equal(parent.day, frame.day)
    frame["base_high"] = parent.base_wei.to_numpy() >= env.median
    frame["full"] = parent.x.to_numpy() >= 1
    frame["tip_band"] = BANDS[band(frame.q_wei)]
    hazard, support = env.factual(frame)
    frame["p_h1"], frame["p_h5"] = hazard[:, 0], 1 - (1 - hazard).prod(axis=1)
    frame["support_h1"], frame["support_all5"] = support[:, 0], support.all(axis=1)
    # Reconstruct the training risk sets, not just totals of unique initial offers.
    keys = ["tip_band", "base_high", "full"]
    index = pd.MultiIndex.from_product([BANDS, [False, True], [False, True]], names=keys)
    cells = []
    for step in range(1, 6):
        part = frame.loc[frame.split.eq("train") & frame.known_through.ge(step)]
        counts = (
            part.assign(event=part.event_step.eq(step))
            .groupby(keys)
            .agg(
                n=("q_wei", "size"),
                events=("event", "sum"),
                groups=("group", "nunique"),
                parents=("parent_height", "nunique"),
            )
            .reindex(index, fill_value=0)
        )
        for col in counts:
            old = env.surface[col][step - 1, 0, :, 0, :, :].ravel()
            np.testing.assert_array_equal(counts[col], old)
        counts["hazard"] = env.surface["history"][step - 1, 0, :, 0, :, :].ravel()
        # Necessary but not sufficient: the evaluator also checks base, age and exact tip ranges.
        counts["enough_groups_parents"] = counts.groups.ge(20) & counts.parents.ge(5)
        cells.append(counts.reset_index().assign(step=step))
    cells = pd.concat(cells, ignore_index=True)
    if not cells.loc[cells.tip_band.eq("zero"), "enough_groups_parents"].any():
        assert not support[frame.q_wei.eq(0)].any()
    summaries = []
    for sample in [frame.assign(day="all"), frame]:
        summaries.append(
            sample.groupby(["split", "day", "tip_band"], sort=False)
            .agg(
                n=("q_wei", "size"),
                groups=("group", "nunique"),
                parents=("parent_height", "nunique"),
                known_h1=("y", "count"),
                y_h1=("y", "sum"),
                p_h1=("p_h1", "mean"),
                known_h5=("y5", "count"),
                y_h5=("y5", "sum"),
                p_h5=("p_h5", "mean"),
                support_h1=("support_h1", "mean"),
                support_all5=("support_all5", "mean"),
            )
            .reset_index()
        )
    return cells, pd.concat(summaries, ignore_index=True)


def run(out):
    np.testing.assert_array_equal(band(survival.Q), np.arange(7))
    np.testing.assert_array_equal(band(survival.Q + 1), np.arange(1, 8))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pilot = internal()
    cells, factual = history()
    for name, result in zip(FILES, (pilot, cells, factual), strict=True):
        result.to_csv(out / name, index=False)
    print(factual.loc[factual.day.eq("all") & factual.tip_band.eq("zero")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=ROOT / "outputs/p50_audit")
    run(parser.parse_args().out)
