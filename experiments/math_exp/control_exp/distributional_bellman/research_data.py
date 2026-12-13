"""Causal prototype-state signals and training-only probability calibration."""

import argparse
import json
import os
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from blockweaver import open_dataset
from numpy.lib.stride_tricks import sliding_window_view

from ..paper_timing_cohort import DATASET_ID, DATASET_SHA256, PAPER_WINDOWS, paper_origins
from ..paper_timing_ml import digest
from . import combination
from .capacity import OUTPUT, ROOT, load_fit, peak_rss_bytes, predict

RESULTS = OUTPUT.parent / "distributional_refinement"
ENCODERS = ("original", "control", "economic", "calibrated")
COLUMNS = (
    "next",
    "tail_mean",
    "tail_slope",
    "next_prototype_sd",
    "fullness_sd12",
    "log_base_change4",
    "parent_fullness",
    "tail_curvature",
)


def development_blocks():
    dataset = open_dataset(ROOT / "outputs/zenodo-22094893/datasets" / DATASET_ID)
    if str(dataset.dataset_id) != DATASET_ID or dataset.chain_id != 1:
        raise ValueError("Development corpus must be the archived Ethereum corpus")
    if digest(dataset.data_path) != DATASET_SHA256:
        raise ValueError("Development corpus digest mismatch")
    start = PAPER_WINDOWS["training"][0] - 20
    end = PAPER_WINDOWS["validation"][1] + 5
    frame = pd.read_parquet(
        dataset.data_path, filters=[("block_number", ">=", start), ("block_number", "<=", end)]
    )
    np.testing.assert_array_equal(frame.block_number, np.arange(start, end + 1))
    return frame.reset_index(drop=True)


def encoder_fit(encoder="original"):
    if encoder not in ENCODERS:
        raise ValueError(f"Unknown encoder: {encoder}")
    frozen = OUTPUT / "combination_64_price.pkl"
    expected = json.loads((OUTPUT / "selection.json").read_text())["sha256"]
    if digest(frozen) != expected[str(frozen.relative_to(ROOT))]:
        raise ValueError("Changed frozen kernel or prototype means")
    with frozen.open("rb") as stream:
        means = pickle.load(stream)["means"]
    if encoder in ("original", "calibrated"):
        fit = load_fit(64)
    else:
        name = {"control": "control", "economic": "l4_t005"}[encoder]
        path = OUTPUT / "economic" / f"k64_{name}.pkl"
        if digest(path) != expected[str(path.relative_to(ROOT))]:
            raise ValueError("Changed fine-tuned encoder")
        with path.open("rb") as stream:
            fit = pickle.load(stream)
    fit["library"] = {"means": means}
    if encoder == "calibrated":
        fit["calibration"] = json.loads((RESULTS / "calibration.json").read_text())
    return fit


def _history(blocks, rows):
    start, end = int(rows.min()) - 11, int(rows.max()) + 1
    part = blocks.iloc[start:end]
    pos = rows - start
    fullness = 2 * (part.gas_used.to_numpy() / part.gas_limit.to_numpy())
    vol = np.std(sliding_window_view(fullness, 12)[pos - 11], axis=1)
    log_base = np.log(part.base_fee_per_gas.to_numpy() / 1e9)
    return vol, log_base[pos] - log_base[pos - 3], fullness[pos]


def _temper(p, tau):
    weights = np.power(p, 1 / np.asarray(tau).reshape(-1, 1))
    return weights / weights.sum(axis=1, keepdims=True)


def _bands(known, vol, price_cuts, vol_cut):
    return 2 * np.searchsorted(price_cuts, known) + (vol > vol_cut)


def _probabilities(blocks, rows, fit, vol):
    p = predict(blocks, rows, fit)
    if "calibration" in fit:
        cal = fit["calibration"]
        band = _bands(combination.immediate(blocks, rows), vol, cal["price_cuts"], cal["vol_cut"])
        p = _temper(p, np.asarray(cal["temperatures"])[band])
    return p


def features(blocks, rows, fit):
    """One observation per closed parent, matching the first two frozen projections."""
    means = fit["library"]["means"]
    projection = np.column_stack((means[:, 0], means[:, 1:].mean(axis=1)))
    out = []
    for batch in np.array_split(rows, (len(rows) + 16383) // 16384):
        vol, change, fullness = _history(blocks, batch)
        p = _probabilities(blocks, batch, fit, vol)
        baseline = p @ projection
        # Moments use per-prototype donor means. This SD isolates between-prototype dispersion.
        tail = p @ means[:, 1:]
        sd = np.sqrt(np.maximum(0, p @ np.square(means[:, 0]) - np.square(baseline[:, 0])))
        out.append(
            np.column_stack(
                (
                    baseline,
                    (tail[:, 2] - tail[:, 0]) / 2,
                    sd,
                    vol,
                    change,
                    fullness,
                    tail[:, 0] - 2 * tail[:, 1] + tail[:, 2],
                )
            )
        )
    return np.concatenate(out)


def cached_features(blocks, role, encoder="original"):
    if role not in ("training", "validation") or encoder not in ENCODERS:
        raise ValueError("Development cache supports training and validation only")
    rows = paper_origins(blocks, role)
    indices = np.arange(rows[0], rows[-1] + (2 if role == "training" else 4))
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"features_{encoder}_{role}.npy"
    if not path.exists():
        if (RESULTS / "selection.json").exists():
            raise FileNotFoundError(f"Missing frozen cache: {path}")
        started = time.monotonic()
        x = features(blocks, indices, encoder_fit(encoder))
        with tempfile.NamedTemporaryFile(dir=RESULTS, suffix=".npy", delete=False) as tmp:
            np.save(tmp, x)
        os.replace(tmp.name, path)
        info = dict(
            encoder=encoder,
            role=role,
            rows=len(x),
            columns=COLUMNS,
            sha256=digest(path),
            seconds=time.monotonic() - started,
            peak_rss_bytes=peak_rss_bytes(),
        )
        path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    metadata = json.loads(path.with_suffix(".json").read_text())
    if metadata["sha256"] != digest(path):
        raise ValueError(f"Changed signal cache: {path}")
    result = np.load(path, mmap_mode="r")
    if result.dtype != np.float64 or result.shape != (len(indices), len(COLUMNS)):
        raise ValueError("Unexpected signal cache shape or type")
    return result


def _donor_cdf(targets, labels, grid):
    groups = np.bincount(labels)
    if np.any(groups == 0) or not np.isfinite(targets).all():
        raise ValueError("Invalid training donor library")
    return np.stack(
        [(targets[labels == k, :, None] <= grid).mean(axis=0) for k in range(len(groups))]
    )


def fit_calibration(blocks, rows, fit, y, labels, cdf, grid):
    # Each candidate temperature acts on the entire joint prototype distribution.
    candidates = np.array([1.0, 0.875, 1.125, 0.75, 1.25])
    known = combination.immediate(blocks, rows)
    vol = cached_features(blocks, "training")[:-1, 4]
    price_cuts = np.quantile(known, [0.25, 0.5, 0.75])
    vol_cut = np.median(vol)
    bands = _bands(known, vol, price_cuts, vol_cut)
    n = np.bincount(bands, minlength=8)
    sums = np.zeros((len(candidates), 8))
    for i in range(0, len(rows), 8192):
        part = slice(i, i + 8192)
        p = predict(blocks, rows[part], fit)
        truth = (y[part, :, None] <= grid).reshape(len(p), -1)
        for j, tau in enumerate(candidates):
            calibrated = _temper(p, tau)
            brier = np.square(calibrated @ cdf.reshape(len(cdf), -1) - truth).mean(axis=1)
            log_loss = -np.log(np.maximum(calibrated[np.arange(len(p)), labels[part]], 1e-300))
            sums[j] += np.bincount(bands[part], weights=brier + 0.02 * log_loss, minlength=8)
    pooled = sums.sum(axis=1) / n.sum()
    score = (sums + 10_000 * pooled[:, None]) / (n + 10_000)
    return dict(
        price_cuts=price_cuts.tolist(),
        vol_cut=vol_cut,
        grid=grid.tolist(),
        candidates=candidates.tolist(),
        temperatures=candidates[score.argmin(axis=0)].tolist(),
        train_n=n.tolist(),
        pooled_scores=pooled.tolist(),
        cell_scores=score.tolist(),
        loss="average Brier over four horizons and seven thresholds + 0.02 prototype NLL",
        pooled_pseudocount=10_000,
    )


def _forecast_comparison(blocks, rows, fit, encoder, cdf, grid, price_cuts):
    from ..paper_ml_features import future_fullness

    y = future_fullness(blocks, rows)
    quartiles = np.searchsorted(price_cuts, combination.immediate(blocks, rows))
    moments = np.zeros((5, 4, 5))  # quantile groups 0-3; pooled group 4
    counts = np.r_[np.bincount(quartiles, minlength=4), len(rows)]
    for i in range(0, len(rows), 8192):
        part = slice(i, i + 8192)
        r = rows[part]
        p = _probabilities(blocks, r, fit, _history(blocks, r)[0])
        error = p @ fit["library"]["means"] - y[part]
        cdf_error = (p @ cdf.reshape(len(cdf), -1)).reshape(len(r), 4, -1) - (
            y[part, :, None] <= grid
        )
        # Last threshold is exactly one, independent of the midpoint quadrature grid.
        values = np.stack(
            (
                error,
                np.abs(error),
                np.square(error),
                2 * np.square(cdf_error[:, :, :-1]).mean(axis=2),
                np.square(cdf_error[:, :, -1]),
            ),
            axis=-1,
        )
        moments[-1] += values.sum(axis=0)
        for group in range(4):
            moments[group] += values[quartiles[part] == group].sum(axis=0)
    metrics = ("bias", "mae", "mse", "crps_grid", "brier_at_one")
    records = []
    for group, n in enumerate(counts):
        if n:
            for h in range(4):
                records.append(
                    dict(
                        encoder=encoder,
                        price_group="all" if group == 4 else group + 1,
                        horizon=h + 1,
                        n=int(n),
                        **dict(zip(metrics, moments[group, h] / n, strict=True)),
                    )
                )
    return records


def learning(blocks):
    """Run after kernel selection. Fit the calibrator exclusively on original training labels."""
    from ..paper_ml_features import future_fullness
    from ..paper_ml_paths import GRID
    from .capacity import donor_labels

    if (RESULTS / "selection.json").exists():
        raise FileExistsError("Learning is closed for this frozen run")
    if not (RESULTS / "kernel_stage.json").is_file():
        raise FileNotFoundError("Kernel ablations must finish before the learning stage")
    started = time.monotonic()
    train, val = [paper_origins(blocks, role) for role in ("training", "validation")]
    fit = encoder_fit()
    labels = donor_labels(blocks, fit)
    y = future_fullness(blocks, train)
    grid = np.arange(0.25, 2, 0.25)
    cal = fit_calibration(blocks, train, fit, y, labels, _donor_cdf(y, labels, grid), grid)
    cal["training_seconds"] = time.monotonic() - started
    RESULTS.mkdir(parents=True, exist_ok=True)
    cal_path = RESULTS / "calibration.json"
    if cal_path.exists():
        previous = json.loads(cal_path.read_text())
        if any(previous[key] != value for key, value in cal.items() if key != "training_seconds"):
            raise ValueError("Existing learned calibration differs from this training run")
    else:
        cal_path.write_text(json.dumps(cal, indent=2) + "\n")
    grid = np.r_[GRID, 1.0]
    cdf = _donor_cdf(y, labels, grid)
    records = []
    for encoder in ENCODERS:
        for role in ("training", "validation"):
            cached_features(blocks, role, encoder)
        records += _forecast_comparison(
            blocks, val, encoder_fit(encoder), encoder, cdf, grid, cal["price_cuts"]
        )
    pd.DataFrame(records).to_csv(RESULTS / "encoder_forecasts_validation.csv", index=False)
    info = dict(
        seconds=time.monotonic() - started,
        peak_rss_bytes=peak_rss_bytes(),
        encoder_files={
            name: digest(OUTPUT / "economic" / f"k64_{name}.pkl") for name in ("control", "l4_t005")
        },
        source_sha256=digest(Path(__file__)),
    )
    (RESULTS / "encoder_resources.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["original", "learning"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    blocks = development_blocks()
    if args.stage == "original":
        for role in ("training", "validation"):
            cached_features(blocks, role)
    else:
        learning(blocks)


if __name__ == "__main__":
    main()
