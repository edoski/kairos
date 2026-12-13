"""Costo della sola base fee sulle stesse origini del confronto completo."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.mempool_audit import sha256


def build(root):
    base = root / "outputs/control_exp"
    folder = base / "end_to_end/cohort"
    decisions_file = base / "distributional_bellman/decisions_testing.parquet"
    freeze_file = base / "distributional_bellman/selection.json"
    freeze = json.loads(freeze_file.read_text())
    replay = json.loads((base / "distributional_bellman/replay_testing.json").read_text())
    spec = freeze["frozen_model"]
    if (
        replay["lock_sha256"] != sha256(freeze_file)
        or freeze["winner"]["name"] != "combination_64_price"
        or (spec["prototypes"], spec["first_signal_bins"], spec["second_signal_bins"])
        != (64, 32, 4)
    ):
        raise ValueError("Il confronto richiede il freeze MLP64 32×4 originale")
    archive = pd.read_parquet(decisions_file)
    episodes = pd.read_parquet(folder / "episodes.parquet").query("split in ['test','validation']")
    market = pd.read_parquet(
        folder / "blocks.parquet", columns=["parent_height", "base_wei", "timestamp", "cutoff_ms"]
    ).set_index("parent_height")
    df = episodes.merge(archive, on="parent_height", how="left", validate="one_to_one")
    if df.isna().any().any() or not np.array_equal(
        df.timestamp_utc_s, market.loc[df.parent_height].timestamp
    ):
        raise ValueError("Replay storico o timestamp mancanti")
    values = df[[f"base_plus_{i}_wei" for i in range(1, 6)]].to_numpy()
    for i in range(5):
        if not np.array_equal(values[:, i], market.loc[df.parent_height + i + 1].base_wei):
            raise ValueError("Fee archiviata diversa dal Corpus")
    current = df[["parent_height", "day", "split", "timestamp_utc_s"]].copy()
    current["cutoff_ms"] = market.loc[df.parent_height].cutoff_ms.to_numpy()
    for key, name in [("winner", "sequential"), ("kairos", "rolling")]:
        offset = df[key].to_numpy()
        if ((offset < 1) | (offset > 5)).any():
            raise ValueError("Offset storico non valido")
        current[name + "_offset"] = offset
        current[name + "_base_wei"] = values[np.arange(len(df)), offset - 1]
        current[name + "_first_min"] = offset - 1 == values.argmin(axis=1)
    current["delta_wei"] = current.sequential_base_wei - current.rolling_base_wei
    current.to_parquet(folder / "timing_only_by_origin.parquet", index=False)
    summary = []
    for split, rows in current.groupby("split"):
        for name, seconds in [("UTC hour", 3600), ("UTC day", 86400)]:
            groups = rows.groupby(rows.cutoff_ms // (1000 * seconds)).delta_wei.agg(
                ["sum", "count"]
            )
            rng = np.random.default_rng(2026)
            sel = rng.integers(len(groups), size=(5000, len(groups)))
            samples = groups["sum"].to_numpy()[sel].sum(axis=1) / groups["count"].to_numpy()[
                sel
            ].sum(axis=1)
            low, high = (
                np.quantile(samples, [0.025, 0.975]) if len(groups) > 1 else (np.nan, np.nan)
            )
            summary.append(
                dict(
                    split=split,
                    cluster=name,
                    clusters=len(groups),
                    origins=len(rows),
                    sequential_mean_wei=rows.sequential_base_wei.mean(),
                    rolling_mean_wei=rows.rolling_base_wei.mean(),
                    sequential_first_min_pct=100 * rows.sequential_first_min.mean(),
                    rolling_first_min_pct=100 * rows.rolling_first_min.mean(),
                    delta_wei=rows.delta_wei.mean(),
                    lower_wei=low,
                    upper_wei=high,
                )
            )
    summary = pd.DataFrame(summary)
    summary.to_csv(folder / "timing_only_summary.csv", index=False)
    (folder / "timing_only_manifest.json").write_text(
        json.dumps(
            dict(
                source=str(decisions_file.relative_to(root)),
                sha256=sha256(decisions_file),
                selection_sha256=sha256(base / "distributional_bellman/selection.json"),
                episodes_sha256=sha256(folder / "episodes.parquet"),
                seed=2026,
                resamples=5000,
                method=(
                    "Paired percentile bootstrap of intact nonoverlapping UTC clusters, "
                    "origin weighted, historical base-only policies, fixed cohort, two days."
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    print(build(parser.parse_args().root).to_string(index=False))
