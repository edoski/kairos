"""Chronologically cross-fit the archived 64-prototype fullness coordinates."""

import fcntl
import json
import os
import pickle
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..distributional_bellman.research_data import encoder_fit
from ..distributional_bellman.sequential import signals
from ..inclusion_boosting import _external_python
from ..paper_ml_features import future_fullness
from ..paper_ml_prototypes import CFG
from ..paper_timing_cohort import paper_origins
from .data import CACHE, PURGE, RAW_COLS, REFINEMENT, ROOT, digest, read_blocks, warm_start


def train_prefix(x, y, directory):
    n = len(y)
    path = directory / f"encoder_{n}.pkl"
    if path.exists():
        with path.open("rb") as stream:
            return pickle.load(stream)
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        np.save(work / "y.npy", y.astype("f4"))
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
            check=True,
            env={**os.environ, "LOKY_MAX_CPU_COUNT": "2"},
        )
        labels = np.load(work / "labels.npy")
        centers = np.load(work / "centers.npy")
    means = np.stack([y[labels == k].mean(axis=0) for k in range(64)])
    if not np.all(np.isfinite(means)):
        raise ValueError("Missing training support for a prototype")
    raw = torch.from_numpy(np.ascontiguousarray(x[:n, RAW_COLS]))
    scale, loc = torch.std_mean(raw, dim=0, correction=0)
    scale = torch.where(scale > 0, scale, 1)
    raw.sub_(loc).div_(scale).clamp_(-CFG["clip_sd"], CFG["clip_sd"])
    torch.manual_seed(CFG["seed"])
    order = torch.Generator().manual_seed(CFG["seed"])
    sizes = CFG["hidden"]
    model = nn.Sequential(
        nn.Linear(raw.shape[1], sizes[0]),
        nn.ReLU(),
        nn.Linear(sizes[0], sizes[1]),
        nn.ReLU(),
        nn.Linear(sizes[1], 68),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CFG["learning_rate"], weight_decay=CFG["weight_decay"]
    )
    targets, groups = torch.tensor(y, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)
    for epoch in range(CFG["epochs"]):
        for ids in torch.randperm(n, generator=order).split(CFG["batch"]):
            logits, aux = model(raw[ids]).split((64, 4), dim=1)
            loss = F.cross_entropy(logits, groups[ids]) + CFG["aux_mse_weight"] * F.mse_loss(
                2 * aux.sigmoid(), targets[ids]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        print(f"Prototype prefix {n}, epoch {epoch + 1}/{CFG['epochs']}", flush=True)
    fit = dict(model=model.eval(), centers=centers, loc=loc, scale=scale, library={"means": means})
    partial = path.with_suffix(".tmp")
    with partial.open("wb") as stream:
        pickle.dump(fit, stream, protocol=5)
    partial.replace(path)
    return fit


def prototype_state(role, x, freeze):
    directory = CACHE / role
    path = directory / "prototype.npy"
    metadata = directory / "prototype.json"
    if metadata.exists():
        return np.load(path, mmap_mode="r")
    with (directory / "prototype.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if metadata.exists():
            return np.load(path, mmap_mode="r")
        torch.set_num_threads(2)
        blocks = read_blocks(role, freeze=freeze)
        origins = paper_origins(blocks, role)
        rows = np.arange(origins[0], origins[-1] + 5)
        n = len(origins)
        out = np.lib.format.open_memmap(path, mode="w+", dtype="f4", shape=(len(rows), 5))
        out[:, :3] = x[:, :3]
        if role == "training":
            endpoints = [4096, n // 4, n // 2, 3 * n // 4]
            out[: endpoints[0] + PURGE, 3:5] = warm_start(x[: endpoints[0] + PURGE])
            y = future_fullness(blocks, origins[: endpoints[-2]])
            for i, stop in enumerate(endpoints):
                start = stop + PURGE
                end = len(rows) if i + 1 == len(endpoints) else endpoints[i + 1] + PURGE
                if i < 3:
                    fit = train_prefix(x, y[:stop], directory)
                else:
                    archived = REFINEMENT / "prefix_encoder.pkl"
                    contract = json.loads((REFINEMENT / "selection.json").read_text())["sha256"]
                    if digest(archived) != contract[str(archived.relative_to(ROOT))]:
                        raise ValueError("Archived prefix encoder changed")
                    meta = json.loads((REFINEMENT / "prefix.json").read_text())
                    if meta["fit_n"] != stop or meta["fit_last_height"] != int(
                        blocks.block_number.iloc[rows[stop - 1]]
                    ):
                        raise ValueError("Unexpected training prefix for the archived encoder")
                    with archived.open("rb") as stream:
                        fit = pickle.load(stream)
                assert rows[stop - 1] + 4 < rows[start] - 19
                out[start:end, 3:5] = signals(blocks, rows[start:end], fit)
            details = dict(
                prefix_sizes=endpoints,
                purge=PURGE,
                prefix_sha256={p.name: digest(p) for p in directory.glob("encoder_*.pkl")},
                archived_final_prefix_sha256=digest(archived),
            )
        else:
            out[:, 3:5] = signals(blocks, rows, encoder_fit())
            details = {}
            if role == "validation":
                archived = np.load(REFINEMENT / "features_original_validation.npy", mmap_mode="r")
                error = np.max(np.abs(out[: len(archived), 3:5] - archived[:, :2]))
                np.testing.assert_allclose(
                    out[: len(archived), 3:5], archived[:, :2], atol=2e-6, rtol=0
                )
                details["max_abs_signal_delta_to_archive"] = float(error)
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite prototype projections")
        out.flush()
        details.update(role=role, n=n, source=digest(__file__), sha256=digest(path))
        partial = metadata.with_suffix(".tmp")
        partial.write_text(json.dumps(details, indent=2) + "\n")
        partial.replace(metadata)
        return np.load(path, mmap_mode="r")
