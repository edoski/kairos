"""Day-paired cost contrasts for the capacity and volatility ablations on validation."""

import numpy as np
import pandas as pd

from ..stopping_metrics import _draw_counts
from .capacity import OUTPUT


def main():
    source = OUTPUT.parent / "paper_stopping/archive_validation.parquet"
    frame = pd.read_parquet(
        source,
        columns=["parent_height", "timestamp_utc_s", *(f"base_plus_{i}_wei" for i in range(1, 6))],
    )
    fees = frame.iloc[:, 2:].to_numpy()
    days, grp = np.unique(frame.timestamp_utc_s // 86400, return_inverse=True)
    if np.any(np.diff(days) != 1):
        raise ValueError("Nonconsecutive dates in validation")
    n = np.bincount(grp)

    def cost(name):
        actions = pd.read_parquet(
            OUTPUT / f"{name}_validation.parquet", columns=["parent_height", "offset"]
        )
        np.testing.assert_array_equal(actions.parent_height, frame.parent_height)
        return fees[np.arange(len(frame)), actions.offset.to_numpy() - 1].astype(np.int64)

    comparisons = [
        ("capacity_K64_B8", "capacity_K32_B8"),
        ("capacity_K128_B8", "capacity_K64_B8"),
        ("capacity_K64_B16", "capacity_K64_B8"),
        ("capacity_vol_K64_B8_uniform", "capacity_K64_B8"),
        ("capacity_vol_K64_B16_uniform", "capacity_K64_B16"),
    ]
    result = []
    for first, second in comparisons:
        d = cost(first) - cost(second)
        s = np.bincount(grp, weights=d)
        for span in (1, 3):
            counts = _draw_counts(len(n), span, 5000, 2026)
            lo, hi = np.quantile((counts @ s) / (counts @ n), [0.025, 0.975])
            result.append(
                dict(
                    candidate=first,
                    reference=second,
                    origins=len(grp),
                    days=len(days),
                    block_days=span,
                    delta_wei=d.mean(),
                    lo95_wei=lo,
                    hi95_wei=hi,
                    days_cheaper=(s < 0).sum(),
                    seed=2026,
                    resamples=5000,
                )
            )
    pd.DataFrame(result).to_csv(OUTPUT / "capacity_paired_validation.csv", index=False)


if __name__ == "__main__":
    main()
