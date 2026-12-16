"""Secondary, differently selected denominators. These figures are not common hits."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze import cache_path, resample


def metrics(values):
    b, k, bp, kp, kb, ks, k25, pay25, n = values.T
    gap = kp / k - bp / b
    return np.column_stack(
        [
            ks / k,
            kb / k,
            (kp - kb) / k,
            kp / k,
            bp / b,
            -gap,
            bp / b - kb / k,
            100 * (kp / k - pay25 / k25) / gap,
            (bp - pay25) / n,
        ]
    )


def run(dest):
    ids = pd.read_csv(dest / "origini.csv")
    k = pd.read_csv(dest / "conto_p50.csv")
    b, q = [pd.read_parquet(cache_path(dest, "instant", x)) for x in ("M4", "K25")]
    np.testing.assert_array_equal(k.origin, ids.origin)
    values = np.column_stack(
        [
            b.inclusion,
            k.massa,
            b.paid,
            k.totale,
            k.base,
            k.base_submit,
            q.inclusion,
            q.paid,
            np.ones(len(ids)),
        ]
    )
    draws = metrics(resample(ids, values))
    assert np.isfinite(draws).all()
    cols = [
        "k_submit",
        "k_base",
        "k_tip",
        "k_tot",
        "b_tot",
        "delta_totale",
        "delta_solo_base",
        "gap_reduction_K25_pct",
        "M4_minus_K25_spend_origin",
    ]
    df = pd.DataFrame(
        {
            "metric": cols,
            "value": metrics(values.sum(0))[0],
            "lo": np.quantile(draws, 0.025, axis=0),
            "hi": np.quantile(draws, 0.975, axis=0),
        }
    )
    for day in ids.day.unique():
        df[day] = metrics(values[ids.day == day].sum(0))[0]
    df.to_csv(dest / "conti_separati.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
