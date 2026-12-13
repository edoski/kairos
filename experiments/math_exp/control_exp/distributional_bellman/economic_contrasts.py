"""Contrasti appaiati del fine-tuning sulla sola validation cronologica."""

import numpy as np
import pandas as pd

from ..paper_timing_cohort import PAPER_WINDOWS
from ..stopping_metrics import _draw_counts
from .economic import OUTPUT


def main():
    fee_cols = [f"base_plus_{i}_wei" for i in range(1, 6)]
    archive = pd.read_parquet(
        OUTPUT.parent.parent / "paper_stopping/archive_validation.parquet",
        columns=["parent_height", "timestamp_utc_s", *fee_cols],
    )
    first, last = PAPER_WINDOWS["validation"]
    np.testing.assert_array_equal(archive.parent_height, np.arange(first, last + 1))
    day, cluster = np.unique(archive.timestamp_utc_s // 86400, return_inverse=True)
    np.testing.assert_array_equal(np.diff(day), np.ones(len(day) - 1))
    n = np.bincount(cluster)
    fees = archive[fee_cols].to_numpy(dtype=np.int64)
    results = []
    for path in sorted(OUTPUT.glob("validation_offsets_*.parquet")):
        offsets = pd.read_parquet(path)
        np.testing.assert_array_equal(archive.parent_height, offsets.pop("parent_height"))
        if "control" not in offsets:
            continue
        heads = np.arange(len(fees))
        ref = fees[heads, offsets.control - 1]
        for name in offsets.columns.difference(["control"]):
            delta = fees[heads, offsets[name] - 1] - ref
            totals = np.bincount(cluster, weights=delta)
            for span in (1, 3):
                counts = _draw_counts(len(n), span, 5000, 2026)
                lower, upper = np.quantile((counts @ totals) / (counts @ n), [0.025, 0.975])
                results.append(
                    dict(
                        experiment=path.stem.split("offsets_")[1],
                        name=name,
                        reference="control",
                        span_days=span,
                        days=len(day),
                        resamples=5000,
                        seed=2026,
                        n=len(fees),
                        delta_wei=delta.mean(),
                        lower_wei=lower,
                        upper_wei=upper,
                        days_with_lower_cost=int(np.sum(totals < 0)),
                    )
                )
    pd.DataFrame(results).to_csv(OUTPUT / "validation_paired_vs_control.csv", index=False)


if __name__ == "__main__":
    main()
