"""Closed-parent predictors and disjoint fee labels on the original K=5 cohorts."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..distributional_bellman.tree import next_price
from ..paper_ml_features import feature_names
from ..paper_ml_prototypes import CFG, inputs
from ..paper_timing_cohort import DATASET_ID, DATASET_SHA256, PAPER_WINDOWS, paper_origins

ROOT = Path(__file__).resolve().parents[4]
OUTPUT = ROOT / "outputs/control_exp/continuation_bellman"
CACHE = OUTPUT / "data"
REFINEMENT = OUTPUT.parent / "distributional_refinement"
RAW_NAMES = feature_names() + [
    f"{fn}_{period}s" for period in CFG["periods_seconds"] for fn in ("sin", "cos")
]
MINIMAL = ["child_base_gwei", "log_child_base_gwei", "fullness"]
SIGNALS = MINIMAL + ["predicted_next_fullness", "predicted_mean_tail_fullness"]
HISTORY = SIGNALS + [name for name in RAW_NAMES if name not in MINIMAL]
ENRICHED = HISTORY + [
    "log_base_return_sd19",
    "log_price_above_mean20",
    "log_tx_above_mean20",
    "log_gas_per_tx_above_mean20",
]
NAMES = dict(
    minimal=MINIMAL, signals=SIGNALS, history=HISTORY, enriched=ENRICHED, prototype=SIGNALS
)
RAW_COLS = [ENRICHED.index(name) for name in RAW_NAMES]
PURGE, WARMUP, REFIT, BATCH = 25, 4096, 16384, 8192


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_role(role, freeze=None):
    if role not in PAPER_WINDOWS:
        raise ValueError(f"Unsupported historical cohort {role!r}")
    if role == "testing":
        path = Path(freeze) if freeze is not None else OUTPUT / "freeze.json"
        if path.resolve() != (OUTPUT / "freeze.json").resolve() or not path.is_file():
            raise RuntimeError("Historical cohort requires the completed winner freeze")
        lock = json.loads(path.read_text())
        winner = lock.get("winner")
        if not winner or winner != lock.get("config", {}).get("name"):
            raise RuntimeError("Historical cohort requires a named frozen winner")
        policy = OUTPUT / "development" / winner / "policy.pkl"
        if (
            lock.get("policy_file") != str(policy.relative_to(OUTPUT))
            or not policy.is_file()
            or digest(policy) != lock.get("sha256", {}).get(str(policy.relative_to(ROOT)))
        ):
            raise RuntimeError("Frozen winner policy file or digest mismatch")


def read_blocks(role, *, freeze=None):
    require_role(role, freeze)
    directory = ROOT / "outputs/zenodo-22094893/datasets" / DATASET_ID
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / "blocks.parquet"
    if (
        manifest["dataset_id"] != DATASET_ID
        or manifest["chain"]["chain_id"] != 1
        or digest(path) != DATASET_SHA256
    ):
        raise ValueError("Changed original Ethereum corpus")
    first, last = PAPER_WINDOWS[role]
    blocks = pd.read_parquet(
        path, filters=[("block_number", ">=", first - 20), ("block_number", "<=", last + 5)]
    ).reset_index(drop=True)
    np.testing.assert_array_equal(blocks.block_number, np.arange(first - 20, last + 6))
    return blocks


def fill_history(out, blocks, rows):
    """Use at most 20 closed blocks. The allowed fee of the forming child uses only its parent."""
    for i in range(0, len(rows), BATCH):
        sl = slice(i, i + BATCH)
        idx = rows[sl]
        raw = inputs(blocks, idx)
        out[sl, RAW_COLS] = raw
        first, last = int(idx[0]) - 19, int(idx[-1]) + 1
        part = blocks.iloc[first:last]
        base = np.log(part.base_fee_per_gas.to_numpy() / 1e9)
        gas_tx = np.log1p(part.gas_used.to_numpy() / np.maximum(part.tx_count.to_numpy(), 1))
        out[sl, -4] = sliding_window_view(np.diff(base), 19).std(axis=1)
        out[sl, -3] = base[19:] - sliding_window_view(base, 20).mean(axis=1)
        out[sl, -2] = (
            raw[:, RAW_NAMES.index("log_tx_count")] - raw[:, RAW_NAMES.index("log_tx_count_mean20")]
        )
        out[sl, -1] = gas_tx[19:] - sliding_window_view(gas_tx, 20).mean(axis=1)


def warm_start(x):
    return x[:, [ENRICHED.index("fullness"), ENRICHED.index("fullness_mean4")]]


def signal_design(x):
    raw = x[:, RAW_COLS].astype("f8")
    return np.column_stack((np.ones(len(raw)), raw))


def ridge_weights(gram, cross):
    # Standardized columns and unit ridge penalty in summed squared loss; unpenalized intercept.
    n = gram[0, 0]
    variance = np.maximum(gram.diagonal()[1:] / n - (gram[0, 1:] / n) ** 2, 0)
    penalty = np.r_[0, np.where(variance > 1e-12, variance, 1)]
    return np.linalg.solve(gram + np.diag(penalty), cross)


def apply_signals(x, weights, start, stop):
    for i in range(start, stop, BATCH):
        sl = slice(i, min(stop, i + BATCH))
        x[sl, 3:5] = np.clip(signal_design(x[sl]) @ weights, 0, 2)


def training_signals(x, target, *, warm=WARMUP, refit=REFIT, purge=PURGE):
    """Expanding sufficient statistics. Every signal block uses only purged earlier labels."""
    n = len(target)
    width = len(RAW_COLS) + 1
    gram, cross = np.zeros((width, width)), np.zeros((width, 2))
    seen = 0
    x[:warm, 3:5] = warm_start(x[:warm])
    end_points = list(range(warm, len(x), refit)) + [len(x)]
    for j, left in enumerate(end_points):
        fit_end = min(left - purge, n) if j + 1 < len(end_points) else n
        for i in range(seen, fit_end, BATCH):
            stop = min(i + BATCH, fit_end)
            z = signal_design(x[i:stop])
            gram += z.T @ z
            cross += z.T @ target[i:stop]
        seen = fit_end
        weights = ridge_weights(gram, cross)
        if j + 1 < len(end_points):
            apply_signals(x, weights, left, end_points[j + 1])
    return weights


def build(role, directory, freeze):
    blocks = read_blocks(role, freeze=freeze)
    origins = paper_origins(blocks, role)
    rows = np.arange(origins[0], origins[-1] + 5)
    b = next_price(
        *(blocks[c].to_numpy()[rows] for c in ("base_fee_per_gas", "gas_used", "gas_limit"))
    )
    actual = blocks.base_fee_per_gas.to_numpy()[rows + 1]
    np.testing.assert_array_equal(b, actual)
    x = np.lib.format.open_memmap(
        directory / "x.npy", mode="w+", dtype="f4", shape=(len(rows), len(ENRICHED))
    )
    x[:, 0] = b / 1e9
    fill_history(x, blocks, rows)
    if role == "training":
        full = 2 * blocks.gas_used.to_numpy() / blocks.gas_limit.to_numpy()
        yy = sliding_window_view(full[rows[0] + 1 :], 4)[: len(origins)]
        weights = training_signals(x, np.column_stack((yy[:, 0], yy[:, 1:].mean(axis=1))))
        np.savez(directory / "signal_full_training.npz", weights=weights)
    else:
        with np.load(CACHE / "training/signal_full_training.npz") as learned:
            apply_signals(x, learned["weights"], 0, len(x))
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite predictor")
    x.flush()
    for key, values in dict(
        b=b,
        parent_height=blocks.block_number.to_numpy()[rows],
        timestamp=blocks.timestamp.to_numpy()[rows],
    ).items():
        np.save(directory / f"{key}.npy", values.astype("i8"))
    return dict(
        paper_origins=len(origins),
        first_height=int(blocks.block_number.iloc[rows[0]]),
        sha256_corpus=DATASET_SHA256,
        columns=ENRICHED,
        purge=PURGE,
        warmup=WARMUP,
        refit=REFIT,
        source=digest(__file__),
        sha256={p.name: digest(p) for p in sorted(directory.glob("*.np*"))},
    )


def load_role(role, state, *, freeze=None):
    """Return X, integer Bnext, height, UTC seconds; all have N+4 contiguous parent rows."""
    require_role(role, freeze)
    if state not in NAMES:
        raise ValueError(f"Unknown state {state}")
    if role != "training" and not (CACHE / "training/metadata.json").exists():
        load_role("training", "minimal")
    directory = CACHE / role
    directory.mkdir(exist_ok=True, parents=True)
    meta = directory / "metadata.json"
    if not meta.exists():
        with (directory / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not meta.exists():
                info = build(role, directory, freeze)
                partial = meta.with_suffix(".tmp")
                partial.write_text(json.dumps(info, indent=2) + "\n")
                partial.replace(meta)
    arrays = [
        np.load(directory / (k + ".npy"), mmap_mode="r")
        for k in ("x", "b", "parent_height", "timestamp")
    ]
    if state == "prototype":
        from .data_prototype import prototype_state

        arrays[0] = prototype_state(role, arrays[0], freeze)
    else:
        arrays[0] = arrays[0][:, : len(NAMES[state])]
    return tuple(arrays)


def load_comparators(role, *, freeze=None):
    require_role(role, freeze)
    if role == "training":
        raise ValueError("Comparators available only on validation and historical replay")
    path = REFINEMENT / f"decisions_{role}.parquet"
    meta = json.loads((REFINEMENT / f"replay_{role}.json").read_text())
    if digest(path) != meta["sha256"][path.name]:
        raise ValueError("Changed archived decisions")
    names = [
        "parent_height",
        "timestamp_utc_s",
        "kairos",
        "previous",
        "winner",
        *(f"base_plus_{i}_wei" for i in range(1, 6)),
    ]
    return pd.read_parquet(path, columns=names).rename(
        columns={"previous": "sequential32", "winner": "refined64"}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["training", "validation"])
    parser.add_argument("state", choices=NAMES, default="enriched", nargs="?")
    args = parser.parse_args()
    print(load_role(args.role, args.state)[0].shape, flush=True)
