"""Bounded Ethereum paper cohorts and train-only 64-prototype designs for epoch/history fits."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..distributional_bellman.capacity import ROOT, peak_rss_bytes
from ..inclusion_boosting import _external_python
from ..paper_ml_features import feature_names, future_fullness
from ..paper_ml_prototypes import CFG, inputs
from ..paper_timing_cohort import DATASET_ID, DATASET_SHA256, PAPER_WINDOWS, paper_origins
from ..paper_timing_ml import digest
from ..predictive_error.train import design
from ..temporal_bellman.data import prefix_codebook
from ..temporal_bellman.encoders import _digest

OUT = ROOT / "outputs/control_exp/epoch_history"
WINDOWS = ("full", "90d", "30d")
CORPUS = ROOT / "outputs/zenodo-22094893/datasets" / DATASET_ID


def get_blocks(role="validation"):
    """Verify the paper manifest's entire time extent before opening its parquet."""
    if role not in ("training", "validation", "testing"):
        raise ValueError(f"Unsupported paper role {role}")
    if role == "testing":
        lock = json.loads((OUT / "selection.json").read_text())
        if lock.get("role") != "validation":
            raise ValueError("Historical scoring requires a chronological validation selection")
    info = json.loads((CORPUS / "manifest.json").read_text())
    extent = info["resolved_range"]
    if not (
        info["dataset_id"] == DATASET_ID
        and info["chain"]["chain_id"] == 1
        and info["output"]["sha256"] == DATASET_SHA256
        and 1764720000 <= extent["from_timestamp"] < extent["to_timestamp"] < 1784764800
        and extent["from_block"] == 23935694
        and extent["to_block"] == 25590229
    ):
        raise ValueError("Corpus identity or authorized December 2025–July 2026 extent mismatch")
    path = CORPUS / "blocks.parquet"
    if digest(path) != DATASET_SHA256:
        raise ValueError("Unexpected paper parquet digest")
    lo, hi = PAPER_WINDOWS["training"][0] - 20, PAPER_WINDOWS[role][1] + 5
    frame = pd.read_parquet(path, filters=[("block_number", ">=", lo), ("block_number", "<=", hi)])
    np.testing.assert_array_equal(frame.block_number, np.arange(lo, hi + 1))
    stamp = frame.timestamp.to_numpy()
    if not (
        extent["from_timestamp"] <= stamp[0] < stamp[-1] <= extent["to_timestamp"]
        and (np.diff(stamp) > 0).all()
    ):
        raise ValueError("Invalid observed timestamps")
    return frame.reset_index(drop=True)


def training_rows(blocks, window):
    rows = paper_origins(blocks, "training")
    if window not in WINDOWS:
        raise ValueError(f"Unknown training window {window}")
    if window != "full":
        ts = blocks.timestamp.to_numpy()[rows]
        cutoff = ts[-1] - int(window[:-1]) * 86400
        rows = rows[np.searchsorted(ts, cutoff, side="right") :]
    return rows


def _short_codebook(targets):
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        np.save(work / "y.npy", targets.astype("f4"))
        subprocess.run(
            [
                _external_python(),
                "-m",
                "experiments.math_exp.control_exp.distributional_bellman.capacity",
                "cluster",
                "64",
                "--work",
                name,
            ],
            cwd=ROOT,
            env={**os.environ, "LOKY_MAX_CPU_COUNT": "2"},
            check=True,
        )
        if (work / "sklearn.txt").read_text() != "1.7.1":
            raise ValueError("Window clustering requires the archived sklearn version 1.7.1")
        labels = np.load(work / "labels.npy").astype("i4")
        centers = np.load(work / "centers.npy")
    pair_i, pair_j = np.triu_indices(4, k=1)
    means, variogram = [], []
    for k in range(64):
        paths = targets[labels == k]
        if not len(paths):
            raise ValueError("Empty training prototype")
        means.append(paths.mean(axis=0))
        variogram.append(np.sqrt(np.abs(paths[:, pair_i] - paths[:, pair_j])).mean(axis=0))
    return labels, centers, np.array(means), np.array(variogram)


def prepare(blocks, window):
    start = time.monotonic()
    rows = training_rows(blocks, window)
    dest = OUT / "data" / window
    if (dest / "manifest.json").is_file():
        get_training(window)
        return dest
    seq, static = design(blocks, rows[0], rows[-1] + 1)
    np.testing.assert_array_equal(inputs(blocks.iloc[: rows[0] + 1], rows[:1])[0], static[19])
    if window == "full":
        fit, labels = prefix_codebook(blocks, rows)
        lib = fit["library"]
        centers, targets, means, variogram = (
            fit["centers"],
            lib["paths"],
            lib["means"],
            lib["variogram"],
        )
    else:
        targets = future_fullness(blocks, rows)
        labels, centers, means, variogram = _short_codebook(targets)
    n = len(rows)
    if n != len(targets) or np.any(np.bincount(labels, minlength=64) == 0):
        raise ValueError("Invalid train-only codebook")
    relative = np.arange(19, 19 + n)
    designed = dict(
        sequence=seq,
        static=static,
        rows=relative,
        targets=targets,
        labels=labels,
        centers=centers,
        means=means,
        variogram=variogram,
    )
    contract = _digest(
        seq[:-1], static[19:-1], targets.astype("f4"), labels, variogram.astype("f4")
    )
    if window == "full":
        archived = torch.load(
            OUT.parent / "predictive_error/validation/activity.pt", weights_only=True
        )
        if archived["contract"]["inputs"] != contract:
            raise ValueError("Activity model input digest disagrees with archived 18-epoch fit")
        scale, loc = torch.std_mean(torch.from_numpy(static[19:-1]), dim=0, correction=0)
        torch.testing.assert_close(loc, fit["loc"], rtol=0, atol=0)
        torch.testing.assert_close(torch.where(scale > 0, scale, 1), fit["scale"], rtol=0, atol=0)
    raw_start, raw_end = int(rows[0]), int(rows[-1])

    def origin(index):
        return {
            "height": int(blocks.block_number.iloc[index]),
            "utc": str(pd.to_datetime(blocks.timestamp.iloc[index], unit="s", utc=True)),
        }

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        build = Path(temp) / "data"
        build.mkdir()
        for key, array in designed.items():
            np.save(build / f"{key}.npy", array)
        metadata = dict(
            dataset_id=DATASET_ID,
            dataset_sha256=DATASET_SHA256,
            dataset_manifest_sha256=digest(CORPUS / "manifest.json"),
            window=window,
            n=n,
            context_first=origin(raw_start - 19),
            first_parent=origin(raw_start),
            last_parent=origin(raw_end),
            last_label=origin(raw_end + 4),
            last_outcome=origin(raw_end + 5),
            boundary=(
                "Full published training cohort or trailing "
                "(last_parent - d UTC days, last_parent]."
            ),
            codebook="Frozen full training fit with labels and donor-moment verification"
            if window == "full"
            else (
                "MiniBatchKMeans fitted to every third float32 target in this window; "
                "all window labels predicted"
            ),
            config={**CFG, "clusters": 64},
            counts=np.bincount(labels).tolist(),
            static_features=feature_names()
            + [f"{s}_{p}s" for p in CFG["periods_seconds"] for s in ("sin", "cos")],
            sequence_channels=["fullness", "log_tx_count", "log_tip_p50", "log_tip_p90"],
            target=(
                "Four fullnesses 2*gasUsed/gasLimit at h+1,...,h+4; "
                "integer fees h+1,...,h+5 only for replay."
            ),
            contract_inputs=contract,
            sha256={p.name: digest(p) for p in sorted(build.glob("*.npy"))},
            wall_seconds=time.monotonic() - start,
            process_peak_rss_bytes=peak_rss_bytes(),
        )
        (build / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        build.rename(dest)
    return dest


def get_training(window):
    if window not in WINDOWS:
        raise ValueError(f"Unknown training window {window}")
    folder = OUT / "data" / window
    info = json.loads((folder / "manifest.json").read_text())
    arrays = {}
    for name, sha in info["sha256"].items():
        path = folder / name
        if digest(path) != sha:
            raise ValueError(f"Training cache digest mismatch: {path}")
        arrays[path.stem] = np.load(path, mmap_mode="c")
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", choices=WINDOWS, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    blocks = get_blocks("training")
    for window in args.windows:
        dest = prepare(blocks, window)
        print(window, dest, flush=True)


if __name__ == "__main__":
    main()
