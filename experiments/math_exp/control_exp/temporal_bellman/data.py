"""Closed-block temporal inputs and training-prefix trajectory laws from the archived MLP."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ..continuation_bellman.data import CACHE, REFINEMENT, ROOT, digest
from ..distributional_bellman.capacity import donor_labels, predict
from ..distributional_bellman.research_data import encoder_fit
from ..distributional_bellman.tree import next_price
from ..paper_ml_features import future_fullness
from ..paper_timing_cohort import DATASET_ID, DATASET_SHA256, PAPER_WINDOWS, paper_origins

OUTPUT = ROOT / "outputs/control_exp/temporal_bellman"
PURGE, MAX_HISTORY = 200, 100
SEQ_NAMES = (
    "fullness",
    "log_base_gwei",
    "log_gas_limit",
    "log_tx_count",
    "interval_seconds",
    "log_tip_p50",
    "log_tip_p90",
    "empty",
    "log_gas_per_tx",
)
STATIC_NAMES = (
    "log_base_gwei",
    "log_child_base_gwei",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "sin_60s",
    "cos_60s",
    "sin_300s",
    "cos_300s",
)


def read_role(role, freeze=None):
    """Only the published training cohort and its protected historical replay are study roles."""
    if role not in ("training", "testing"):
        raise ValueError(f"Unsupported temporal study role {role!r}")
    if role == "testing":
        path = OUTPUT / "freeze.json" if freeze is None else Path(freeze)
        if path.resolve() != (OUTPUT / "freeze.json").resolve() or not path.is_file():
            raise RuntimeError("Historical replay requires the temporal winner freeze")
        lock = json.loads(path.read_text())
        if not lock.get("winner") or not lock.get("sha256"):
            raise RuntimeError("Temporal freeze must identify the winner and its files")
        for name, expected in lock["sha256"].items():
            if digest(ROOT / name) != expected:
                raise RuntimeError(f"Changed file in temporal winner freeze: {name}")
    directory = ROOT / "outputs/zenodo-22094893/datasets" / DATASET_ID
    manifest = json.loads((directory / "manifest.json").read_text())
    source = directory / "blocks.parquet"
    if (
        manifest["dataset_id"] != DATASET_ID
        or manifest["chain"]["chain_id"] != 1
        or digest(source) != DATASET_SHA256
    ):
        raise ValueError("Changed Ethereum corpus")
    first, last = PAPER_WINDOWS[role]
    blocks = pd.read_parquet(
        source,
        filters=[("block_number", ">=", first - MAX_HISTORY), ("block_number", "<=", last + 5)],
    )
    blocks = blocks.reset_index(drop=True)
    np.testing.assert_array_equal(blocks.block_number, np.arange(first - MAX_HISTORY, last + 6))
    return blocks


def network_inputs(blocks):
    """One observation per block, indexed by iloc. A window ends at the closed parent itself."""
    if blocks.isna().any().any():
        raise ValueError("Missing observed block fields")
    h, t, b, g, lim, tx, p50, p90 = (
        blocks[c].to_numpy(dtype=np.int64)
        for c in (
            "block_number",
            "timestamp",
            "base_fee_per_gas",
            "gas_used",
            "gas_limit",
            "tx_count",
            "effective_priority_fee_per_gas_p50",
            "effective_priority_fee_per_gas_p90",
        )
    )
    if (
        not len(t)
        or np.any(np.diff(h) != 1)
        or np.any(np.diff(t) <= 0)
        or np.any(tx < 0)
        or np.any(p50 < 0)
        or np.any(p90 < p50)
    ):
        raise ValueError("Invalid block order or market observation")
    child = next_price(b, g, lim)
    log_base = np.log(b / 1e9)
    # The first interval is padding: all eligible windows start strictly after block index 0.
    seq = np.column_stack(
        (
            2 * (g / lim),
            log_base,
            np.log(lim),
            np.log1p(tx),
            np.diff(t, prepend=t[0]),
            np.log1p(p50),
            np.log1p(p90),
            tx == 0,
            np.log1p(g / np.maximum(tx, 1)),
        )
    ).astype("f4")
    daily = 2 * np.pi * (t % 86400) / 86400
    weekday = 2 * np.pi * ((t // 86400 + 4) % 7) / 7
    minute = 2 * np.pi * (t % 60) / 60
    five_min = 2 * np.pi * (t % 300) / 300
    static = np.column_stack(
        (
            log_base,
            np.log(child / 1e9),
            np.sin(daily),
            np.cos(daily),
            np.sin(weekday),
            np.cos(weekday),
            np.sin(minute),
            np.cos(minute),
            np.sin(five_min),
            np.cos(five_min),
        )
    ).astype("f4")
    return seq, static


def folds(blocks):
    """Chronological expanding prefixes. Last quarter is locked development."""
    rows = paper_origins(blocks, "training")
    parts = {}
    for i, name in enumerate(("fold1", "fold2", "development"), 1):
        cut = len(rows) * i // 4
        train, evaluate = rows[:cut], rows[cut + PURGE : len(rows) * (i + 1) // 4]
        if train[-1] + 5 >= evaluate[0] - MAX_HISTORY:
            raise ValueError("Training outcomes and evaluation contexts overlap")
        parts[name] = train, evaluate
    return parts


def _reference_prefix(n, total):
    if n == total:
        return encoder_fit()
    if n in (total // 4, total // 2):
        p = CACHE / "training" / f"encoder_{n}.pkl"
        contract = json.loads((p.parent / "prototype.json").read_text())
        expected = contract["prefix_sha256"][p.name]
    elif n == 3 * total // 4:
        p = REFINEMENT / "prefix_encoder.pkl"
        contract = json.loads((REFINEMENT / "selection.json").read_text())
        expected = contract["sha256"][str(p.relative_to(ROOT))]
        if json.loads((REFINEMENT / "prefix.json").read_text())["fit_n"] != n:
            raise ValueError("Wrong prefix for archived MLP")
    else:
        raise ValueError(f"No archived encoder on training prefix of length {n}")
    if digest(p) != expected:
        raise ValueError("Changed archived prefix MLP")
    with p.open("rb") as stream:
        return pickle.load(stream)


def prefix_codebook(blocks, rows):
    """Use exactly the frozen MLP codebook learnable at this cutoff, shared by every arm."""
    train = paper_origins(blocks, "training")
    np.testing.assert_array_equal(rows, train[: len(rows)])
    fit = _reference_prefix(len(rows), len(train))
    y = future_fullness(blocks, rows)
    if len(rows) == len(train):
        labels = donor_labels(blocks, fit)
    else:
        # Reconstruct sklearn's float32 nearest-center assignments in bounded batches.
        centers = fit["centers"].astype(np.float32)
        labels = np.empty(len(y), dtype=np.uint8)
        for start in range(0, len(y), 4096):
            sl = slice(start, start + 4096)
            delta = y[sl, None, :].astype(np.float32) - centers
            labels[sl] = np.einsum("nkh,nkh->nk", delta, delta).argmin(axis=1)
    pairs = np.triu_indices(4, k=1)
    moments, variogram = [], []
    for k in range(64):
        paths = y[labels == k]
        if not len(paths):
            raise ValueError("Missing donors for archived prototype")
        moments.append(paths.mean(axis=0))
        variogram.append(np.sqrt(np.abs(paths[:, pairs[0]] - paths[:, pairs[1]])).mean(axis=0))
    np.testing.assert_allclose(moments, fit["library"]["means"], rtol=0, atol=1e-12)
    fit["library"].update(paths=y, variogram=np.asarray(variogram))
    return fit, labels


def reference_probabilities(blocks, rows, fit):
    """Original float32 Torch softmax followed by the archived float64 renormalization."""
    return predict(blocks, rows, fit)


def development_benchmark():
    """Reproduce the published rolling inference on the last quarter of its own training tape."""
    import polars as pl
    import torch

    from kairos.corpus import BlockFrame

    from ..distributional_bellman.study import benchmark
    from ..paper_ml_paths import fee_paths

    blocks = read_role("training")
    _, rows = folds(blocks)["development"]
    heights = blocks.block_number.to_numpy()[rows]
    torch.set_num_threads(2)
    offsets = benchmark(BlockFrame(pl.from_pandas(blocks), chain_id=1), heights)
    fees = fee_paths(blocks, rows)
    if np.any((offsets < 1) | (offsets > 5)):
        raise ValueError("Invalid KAIROS offset")
    chosen = fees[np.arange(len(fees)), offsets - 1]
    directory = OUTPUT / "results/development"
    directory.mkdir(exist_ok=True, parents=True)
    target = directory / "kairos_offsets.parquet"
    pd.DataFrame(
        dict(
            parent_height=heights, timestamp_utc_s=blocks.timestamp.to_numpy()[rows], kairos=offsets
        )
    ).to_parquet(target, index=False)
    metadata = dict(
        n=len(rows),
        first_parent=int(heights[0]),
        last_parent=int(heights[-1]),
        cost_sum_wei=int(chosen.sum()),
        mean_cost_wei=float(chosen.mean()),
        accuracy_pct=float(100 * np.mean(offsets == fees.argmin(axis=1) + 1)),
        counts=np.bincount(offsets, minlength=6)[1:].tolist(),
        sha256=digest(target),
        scope="Descriptive only: these rows belong to the released KAIROS training corpus.",
    )
    (directory / "kairos.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


if __name__ == "__main__":
    print(development_benchmark())
