"""Fit and evaluate the historical prototype architecture at fixed donor and training budgets."""

import argparse
import json
import os
import pickle
import resource
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from ..paper_ml_prototypes import CFG, inputs

ROOT = Path(__file__).resolve().parents[4]
OUTPUT = ROOT / "outputs/control_exp/distributional_bellman"
ORIGINAL = OUTPUT.parent / "paper_timing_ml"


def fit_path(k):
    return ORIGINAL / "prototype_fit.pkl" if k == 32 else OUTPUT / f"fit_{k}.pkl"


def load_fit(k):
    from ..paper_timing_ml import digest

    path = fit_path(k)
    metadata = json.loads(path.with_suffix(".json").read_text())
    if digest(path) != metadata["fit_sha256"]:
        raise ValueError(f"Checkpoint digest mismatch: {path}")
    with path.open("rb") as stream:
        return pickle.load(stream)


def predict(blocks, rows, fit):
    import torch

    k = len(fit["centers"])
    weights = np.empty((len(rows), k), dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, len(rows), 8192):
            part = slice(start, start + 8192)
            x = torch.from_numpy(inputs(blocks, rows[part]))
            x.sub_(fit["loc"]).div_(fit["scale"]).clamp_(-CFG["clip_sd"], CFG["clip_sd"])
            weights[part] = fit["model"](x)[:, :k].softmax(1).numpy()
    weights /= weights.sum(axis=1, keepdims=True)
    if not np.all(np.isfinite(weights)):
        raise ArithmeticError("Nonfinite predictive probabilities")
    return weights


def donor_labels(blocks, fit):
    from ..paper_ml_features import future_fullness
    from ..paper_timing_cohort import paper_origins
    from ..paper_timing_ml import digest

    centers = fit["centers"]
    k = len(centers)
    metadata = json.loads(fit_path(k).with_suffix(".json").read_text())
    if k != 32:
        path = OUTPUT / f"labels_{k}.npy"
        if digest(path) != metadata["label_sha256"]:
            raise ValueError("Donor label digest mismatch")
        labels = np.load(path).astype(np.int32)
    else:
        y = future_fullness(blocks, paper_origins(blocks, "training"))
        norm = np.sum(centers * centers, axis=1)
        labels = np.concatenate(
            [
                (norm - 2 * y[j : j + 4096].astype("f4") @ centers.T).argmin(axis=1)
                for j in range(0, len(y), 4096)
            ]
        ).astype(np.int32)
    np.testing.assert_array_equal(np.bincount(labels), metadata["counts"])
    return labels


def cluster(work, k):
    # The original worker is imported only in its own sklearn process.
    from .. import paper_ml_prototypes

    paper_ml_prototypes.CFG["clusters"] = k
    paper_ml_prototypes.cluster_worker(work)


def train(blocks, ks):
    import torch
    from torch import nn
    from torch.nn import functional as F

    from ..inclusion_boosting import _external_python
    from ..paper_ml_features import future_fullness
    from ..paper_timing_cohort import DATASET_SHA256, paper_origins
    from ..paper_timing_ml import digest, write_json

    started = time.monotonic()
    rows = paper_origins(blocks, "training")
    assert rows[-1] + 5 < paper_origins(blocks, "validation")[0] - 19
    targets = torch.from_numpy(future_fullness(blocks, rows).astype("f4"))
    # Allocate once to avoid keeping all feature-construction temporaries at full cohort size.
    x = torch.empty((len(rows), inputs(blocks, rows[:1]).shape[1]))
    for i in range(0, len(rows), 32768):
        sl = slice(i, i + 32768)
        x[sl] = torch.from_numpy(inputs(blocks, rows[sl]))
    scale, loc = torch.std_mean(x, dim=0, correction=0)
    scale = torch.where(scale > 0, scale, 1.0)
    x.sub_(loc).div_(scale).clamp_(-CFG["clip_sd"], CFG["clip_sd"])
    prep_seconds = time.monotonic() - started
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        np.save(work / "y.npy", targets.numpy())
        for k in ks:
            if k == 32:
                raise ValueError("Use the archived 32-prototype weights")
            fit_start = time.monotonic()
            subprocess.run(
                [_external_python(), "-m", __spec__.name, "cluster", str(k), "--work", tmp],
                check=True,
                env={**os.environ, "LOKY_MAX_CPU_COUNT": "2"},
            )
            labels = np.load(work / "labels.npy")
            groups = torch.from_numpy(labels.astype("i8"))
            centers = np.load(work / "centers.npy")
            shuffle = torch.Generator().manual_seed(CFG["seed"])
            torch.manual_seed(CFG["seed"])
            d1, d2 = CFG["hidden"]
            model = nn.Sequential(
                nn.Linear(x.shape[1], d1),
                nn.ReLU(),
                nn.Linear(d1, d2),
                nn.ReLU(),
                nn.Linear(d2, k + 4),
            )
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=CFG["learning_rate"], weight_decay=CFG["weight_decay"]
            )
            for epoch in range(CFG["epochs"]):
                for ids in torch.randperm(len(x), generator=shuffle).split(CFG["batch"]):
                    pred = model(x[ids])
                    loss = F.cross_entropy(pred[:, :k], groups[ids]) + CFG[
                        "aux_mse_weight"
                    ] * F.mse_loss(2 * pred[:, k:].sigmoid(), targets[ids])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                elapsed = time.monotonic() - fit_start
                print(f"K={k} epoch {epoch + 1}/{CFG['epochs']} elapsed={elapsed:.1f}s", flush=True)
            if not all(torch.isfinite(v).all() for v in model.parameters()):
                raise ArithmeticError("Nonfinite network parameters")
            label_path = OUTPUT / f"labels_{k}.npy"
            np.save(label_path, labels)
            path = fit_path(k)
            with path.open("wb") as stream:
                pickle.dump(
                    dict(model=model.eval(), centers=centers, loc=loc, scale=scale),
                    stream,
                    protocol=5,
                )
            write_json(
                path.with_suffix(".json"),
                dict(
                    config={**CFG, "clusters": k},
                    dataset_sha256=DATASET_SHA256,
                    training_n=len(rows),
                    counts=np.bincount(labels).tolist(),
                    fit_sha256=digest(path),
                    label_sha256=digest(label_path),
                    torch=torch.__version__,
                    sklearn=(work / "sklearn.txt").read_text(),
                    fit_seconds=time.monotonic() - fit_start,
                    preparation_seconds=prep_seconds,
                    max_rss_bytes=peak_rss_bytes(),
                ),
            )


def peak_rss_bytes():
    import sys

    measured = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return measured if sys.platform == "darwin" else measured * 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "cluster", "validation"])
    parser.add_argument("clusters", nargs="+", type=int, choices=[32, 64, 128])
    parser.add_argument("--bins", type=int, default=8)
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stage == "cluster":
        cluster(args.work, args.clusters[0])
        return
    import torch

    from ..paper_timing_cohort import load_paper_blocks

    OUTPUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    blocks = load_paper_blocks(ROOT)
    if args.stage == "train":
        train(blocks, args.clusters)
    else:
        from .capacity_validation import validate

        for k in args.clusters:
            validate(blocks, k, args.bins)


if __name__ == "__main__":
    main()
