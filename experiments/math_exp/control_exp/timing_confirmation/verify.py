"""Read-only comparison, strictly after predictions, actions and scoring have been produced."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..paper_timing_ml import digest
from ..predictive_error.audit import archive
from . import freeze as f


def same(name, heights, actual, expected, atol=0):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or len(a) != len(heights):
        raise ValueError(f"{name}: incompatible shapes {a.shape}, {b.shape}")
    ok = np.isclose(a, b, rtol=0, atol=atol) & np.isfinite(a) if atol else a == b
    if not ok.all():
        bad = np.flatnonzero(~ok.reshape(len(heights), -1).all(1))
        i = bad[0]
        raise ValueError(
            f"{name}: {len(bad)} mismatches, first parent {heights[i]}, "
            f"replay {a[i]}, archive {b[i]}"
        )
    return float(np.max(np.abs(a - b))) if atol else 0


def compare(blocks, rows, fees, result, outcomes):
    h = blocks.block_number.to_numpy()[rows]
    ts = blocks.timestamp.to_numpy()[rows]
    audit = f.read(f.DEST / "audit_testing.json")
    assert audit["archived_sha256"] == digest(f.RESULTS / "decisions_testing.parquet")
    cohort = pd.read_csv(f.DEST / "cohort.csv").set_index("role").loc["testing"]
    n = len(rows)
    report = {}
    with np.load(f.TEST / "evidence.npz") as ref:
        parents = ref["parent"]
        assert len(parents) == cohort.origins == audit["n"]
        assert parents[0] == cohort.first_parent_block and parents[-1] == cohort.last_parent_block
        assert np.all(np.diff(parents) == 1) and np.all(np.diff(ref["ts"]) > 0)
        start, stop = [int(pd.Timestamp(s, tz="UTC").timestamp()) for s in f.WINDOW]
        idx = np.flatnonzero((ref["ts"] >= start) & (ref["ts"] < stop))
        same("height", h, h, parents[idx])
        same("time", h, ts, ref["ts"][idx])
        end = idx[-1] + 4
        signal_heights = blocks.block_number.to_numpy()[20:-2]
        same("signal height", signal_heights, signal_heights, parents[idx[0] : end])
        same(
            "signal time",
            signal_heights,
            blocks.timestamp.to_numpy()[20:-2],
            ref["ts"][idx[0] : end],
        )
        archived = ref["fees"][idx]
        same("fee", h, fees, archived)
        past = archive("testing").set_index(
            ["parent_height", "timestamp_utc_s"], verify_integrity=True
        )
        keys = pd.MultiIndex.from_arrays([h, ts])
        missing = np.flatnonzero(~keys.isin(past.index))
        if len(missing):
            raise ValueError(f"Missing height/time at {keys[missing[0]]}")
        past = past.loc[keys]
        same("archive fee", h, fees, past.filter(regex="^base_plus_"))
        same(
            "kairos rolling",
            h,
            result["offsets"]["kairos"],
            np.load(f.DEST / "rolling_testing.npy")[idx],
        )
        same("kairos parquet", h, result["offsets"]["kairos"], past.kairos)
        same("base parquet", h, result["offsets"]["base"], past.winner)
        oracle = archived.min(1)
        first = (archived == oracle[:, None]).argmax(1) + 1
        for arm, off in result["offsets"].items():
            ref_off = ref[arm + "_offset"][idx]
            same(arm + " offset", h, off, ref_off)
            selected = np.take_along_axis(archived, ref_off[:, None] - 1, axis=1).ravel()
            same(arm + " cost", h, outcomes[arm + "_cost"], selected)
            same(arm + " regret", h, outcomes[arm + "_regret"], selected - oracle)
            same(arm + " hit", h, outcomes[arm + "_hit"], ref_off == first)
            report[arm] = dict(
                mismatches=dict(offset=0, cost=0, regret=0, hit=0),
                total_wei=int(selected.sum()),
                mean_wei=float(selected.mean()),
                regret_wei=float((selected - oracle).mean()),
                hits=int((ref_off == first).sum()),
                accuracy=float((ref_off == first).mean()),
                offset_n=np.bincount(off, minlength=6)[1:].tolist(),
            )
            if arm in f.BELL:
                same(arm + " state", h, result["state"][arm], ref[arm + "_state"][idx])
                x = np.load(f.TEST / f"{arm}.npy", mmap_mode="r")
                report[arm]["signal_max_abs"] = same(
                    arm + " projection",
                    parents[idx[0] : end],
                    result["signals"][arm],
                    x[idx[0] : end, :2],
                    1e-6,
                )
                margins = (result["q"][arm] - fees[:, :4]) / fees[:, :4]
                report[arm]["margin_max_abs"] = same(
                    arm + " margin", h, margins, ref[arm + "_margin"][idx], 1e-12
                )
        same(
            "MLP root value",
            h,
            np.minimum(result["q"]["base"][:, 0], fees[:, 0]),
            past.expected_wei,
            2e-5,
        )
    delta = outcomes.activity_cost - outcomes.kairos_cost
    records = pd.DataFrame(dict(parent=h, ts=ts, band=result["bands"] + 1))
    records[[f"fee{i}" for i in range(1, 6)]] = fees
    daily = []
    for day in np.unique(ts // 86400):
        mask = ts // 86400 == day
        daily.append(
            dict(
                utc=str(pd.Timestamp(day, unit="D").date()),
                n=int(mask.sum()),
                sum_delta_wei=int(delta[mask].sum()),
            )
        )
    receipt = dict(
        status="PASS",
        window_utc=f.WINDOW,
        raw_rows=len(blocks),
        first_raw=int(blocks.block_number.iloc[0]),
        last_raw=int(blocks.block_number.iloc[-1]),
        first_parent=int(h[0]),
        last_parent=int(h[-1]),
        first_ts=int(ts[0]),
        last_ts=int(ts[-1]),
        n=n,
        excluded=0,
        gaps_over_12_seconds=int((np.diff(ts) > 12).sum()),
        price_mismatches=0,
        policy=report,
        delta_wei=float(delta.mean()),
        delta_pct=100 * float(delta.sum()) / int(outcomes.kairos_cost.sum()),
        origins_by_price_band=np.bincount(result["bands"], minlength=4).tolist(),
        daily=daily,
    )
    return pd.concat([records, outcomes], axis=1), receipt


def save(evidence, trace, receipt):
    """Publish once. A repeat must reproduce the existing files."""
    dest = f.OUT / ("dry_run_" + receipt["manifest_sha256"][:12])
    with TemporaryDirectory(dir=f.OUT) as tmp:
        folder = Path(tmp) / "checked"
        folder.mkdir()
        evidence.to_parquet(folder / "origins.parquet", index=False)
        trace.to_csv(folder / "cutoff.csv", index=False)
        receipt["sha256"] = {p.name: digest(p) for p in sorted(folder.iterdir())}
        (folder / "checks.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        if dest.exists():
            for p in folder.iterdir():
                if digest(p) != digest(dest / p.name):
                    raise ValueError(f"Repeat run diverged at {p.name}")
        else:
            folder.rename(dest)
    print("PASS archive and output", dest)
