"""Primary activity TCN minus KAIROS contrast on the complete matched 2027 cohort."""

import numpy as np

from ..stopping_metrics import _draw_counts

DATES = np.arange("2027-01-01", "2027-02-15", dtype="datetime64[D]")


def paired(ts, delta):
    """Use UTC parent seconds and signed per-origin differences in wei/gas."""
    ts, delta = np.asarray(ts), np.asarray(delta)
    if (
        ts.ndim != 1
        or ts.shape != delta.shape
        or ts.dtype.kind not in "iu"
        or delta.dtype.kind != "i"
        or np.any(ts[1:] <= ts[:-1])
    ):
        raise ValueError("Expected strictly increasing timestamps and matched signed integers")
    days, starts, n = np.unique(ts // 86400, return_index=True, return_counts=True)
    if not np.array_equal(days, DATES.astype("i8")):
        raise ValueError("Required all 45 UTC days from 1 January through 14 February 2027")

    # Keep sums exact even when resampling the same high-fee day many times.
    totals = np.add.reduceat(delta.astype(object), starts)
    intervals = {}
    for span in (1, 3, 7):
        draws = _draw_counts(len(days), span, 5000, 2026)
        samples = (draws @ totals) / (draws @ n)
        intervals[str(span)] = np.quantile(
            samples.astype(float), [0.025, 0.975], method="linear"
        ).tolist()
    lo, hi = intervals["3"]
    return {
        "n": len(ts),
        "delta_wei": sum(totals) / len(ts),
        "ci95_wei_by_span_days": intervals,
        "verdict": "lower_cost" if hi < 0 else "higher_cost" if lo > 0 else "inconclusive",
        "daily": [
            {"date_utc": str(date), "n": int(size), "sum_delta_wei": total}
            for date, size, total in zip(DATES, n, totals, strict=True)
        ],
    }
