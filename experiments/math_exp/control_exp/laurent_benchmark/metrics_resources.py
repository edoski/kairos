"""Measure rolling lookup and collect timings with the respective input preparation boundary."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..end_to_end.rolling import policy_rows
from ..end_to_end.study import MAIN

BASE = Path("outputs/control_exp")
STUDY = BASE / "laurent_benchmark"


def record():
    old = BASE / "end_to_end"
    quotes = pd.read_parquet(old / "cohort/priority.parquet")
    heights = pd.read_parquet(
        old / "cohort/episodes.parquet",
        columns=["parent_height"],
        filters=[("split", "==", "test")],
    ).parent_height.to_numpy()
    heads = pd.read_parquet(
        BASE / "paper_timing/kairos_ethereum_actions.parquet",
        filters=[
            ("parent_block", ">=", int(heights.min())),
            ("parent_block", "<=", int(heights.max() + 4)),
        ],
    )
    start = perf_counter()
    actions = policy_rows(heights, quotes, heads)
    seconds = perf_counter() - start
    archive = pd.read_parquet(old / "rolling_actions.parquet").set_index("origin").loc[heights]
    for column in ("submit_step", "tip_p50_wei"):
        if not np.array_equal(actions[column], archive[column]):
            raise ValueError(f"Cached rolling lookup differs for {column}")
    rows = [
        dict(
            policy="rolling_p50",
            seconds=seconds,
            origins=len(heights),
            scope="4 cached heads and parent quantiles; lookup only",
            source="paper_timing/kairos_ethereum_actions.parquet",
        )
    ]
    for model in MAIN:
        path = old / f"bellman/test_{model.removeprefix('bellman_')}_priority_log_4.json"
        r = json.loads(path.read_text())
        rows.append(
            dict(
                policy=model,
                seconds=r["seconds"],
                origins=r["origins"],
                scope="M4 controller and paths; input model fits excluded",
                source=str(path.relative_to(BASE)),
            )
        )
    for day in ("2026-07-20", "2026-07-21"):
        path = STUDY / f"forecast/run_{day}.json"
        r = json.loads(path.read_text())
        rows.append(
            dict(
                policy="laurent_raw",
                seconds=r["seconds"],
                origins=r["origins"],
                transactions=r["transactions"],
                donors=r["draws"],
                day=day,
                scope="daily raw input and queue forecasts, 4 alphas; scoring excluded",
                source=str(path.relative_to(BASE)),
            )
        )
    out = STUDY / "metrics/resources.csv"
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    record()
