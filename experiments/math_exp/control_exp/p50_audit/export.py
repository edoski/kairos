"""Portable per-origin ledgers with one row per policy and initial cutoff."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv

from .analyze import cache_path
from .sweep import BASE, INC, SCENARIOS, Q


def export(dest):
    totals = pd.read_csv(dest / "risultati.csv")
    ids = pd.read_csv(dest / "origini.csv")
    fees = ids[BASE].to_numpy() / 1e9
    for sc in SCENARIOS:
        target = dest / f"eventi_{sc}.csv.gz"
        if target.exists():
            continue
        temp = target.with_suffix(".tmp")
        rows = totals[totals.scenario == sc]
        with pa.CompressedOutputStream(str(temp), "gzip") as sink:
            for i, r in enumerate(rows.itertuples()):
                d = pd.read_parquet(cache_path(dest, sc, r.policy))
                f = d[
                    [
                        *INC,
                        "inclusion",
                        "mass_steps",
                        "base_paid",
                        "priority_paid",
                        "paid",
                        "no_submit",
                        "pending",
                        "attempt_mass",
                        "unsupported_attempt_mass",
                    ]
                ].copy()
                f.insert(0, "origin", ids.origin)
                f.insert(0, "policy", r.policy)
                inc = f[INC].to_numpy()
                np.testing.assert_allclose(f.base_paid, (inc * fees).sum(1), atol=1e-14)
                if r.policy == "ramp_mix":
                    f["submit_step"] = 1
                    for col in Q:
                        f[col] = pd.Series(pd.NA, index=f.index, dtype="Int64")
                else:
                    bids = d[Q].to_numpy()
                    f["submit_step"] = np.where(bids[:, -1] < 0, 0, (bids >= 0).argmax(1) + 1)
                    f[Q] = bids
                    np.testing.assert_allclose(
                        f.priority_paid, (inc * np.maximum(bids, 0)).sum(1) / 1e9, atol=1e-14
                    )
                np.testing.assert_allclose(f.inclusion.sum(), r.included_mass, atol=1e-10)
                csv.write_csv(
                    pa.Table.from_pandas(f, preserve_index=False),
                    sink,
                    write_options=csv.WriteOptions(include_header=i == 0),
                )
        # Stream back from the delivered CSV, not from the source frames.
        checks = []
        for f in pd.read_csv(temp, compression="gzip", chunksize=len(ids)):
            assert f.policy.nunique() == 1
            np.testing.assert_array_equal(f.origin, ids.origin)
            np.testing.assert_allclose(f.inclusion + f.no_submit + f.pending, 1, atol=1e-13)
            np.testing.assert_allclose(f[INC].sum(axis=1), f.inclusion, atol=1e-13)
            np.testing.assert_allclose(f.base_paid + f.priority_paid, f.paid, atol=1e-13)
            checks.append(
                [
                    f.policy.iloc[0],
                    f.paid.mean(),
                    f.mass_steps.sum() / f.inclusion.sum(),
                    100 * f.unsupported_attempt_mass.sum() / f.attempt_mass.sum(),
                ]
            )
        check = pd.DataFrame(checks)
        np.testing.assert_array_equal(check[0], rows.policy)
        np.testing.assert_allclose(
            check[[1, 2, 3]], rows[["spend_origin", "wait_blocks", "out_pct"]], atol=1e-12, rtol=0
        )
        temp.replace(target)
        print("PASS CSV", sc, len(rows) * len(ids), flush=True)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
