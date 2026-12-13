"""Refit each distinct kernel on full training, lock validation, then replay unchanged."""

import gzip
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..epoch_history.data import get_blocks, get_training, training_rows
from ..epoch_history.evaluate import FEE, FROZEN, role_outcomes, score
from ..paper_ml_features import future_fullness
from ..paper_timing_cohort import paper_origins
from ..paper_timing_ml import digest
from ..predictive_error.evaluate import distribution
from ..predictive_error.reduce import crps
from ..predictive_error.train import design
from ..temporal_bellman.encoders import predict_encoder
from ..temporal_bellman.kernel import fit, signals
from . import donors
from .prepare import EPOCHS, OLD, OUT, ROOT, SEEDS, N, checked, fixed, lock, read, rows_for

ARMS = ("fixed", "adaptive")
KEYS = [(s, a, e) for s in SEEDS for a in ARMS for e in EPOCHS if a == "fixed" or e > 18]


def identifier(seed, arm, epoch):
    return f"s{seed}/{'fixed' if epoch == 18 else arm}/e{epoch:03}"


def checkpoint(seed, arm, epoch):
    if arm == "fixed" or epoch == 18:
        p = fixed(seed, epoch)
        sha = read(OUT / "audit.json")["seeds"][str(seed)]["fixed_sha256"][str(epoch)]
    else:
        p = OUT / f"s{seed}/e{epoch:03}.pt"
        sha = read(p.parent / "trajectory.json")["checkpoints"][str(epoch)]
    assert digest(p) == sha
    return p


def check_result(folder, split, path):
    key = read(folder / f"{split}.json")
    assert key["checkpoint"] == digest(path) and key["kernel"] == digest(folder / "kernel.pkl.gz")
    assert key["decisions"] == digest(folder / f"{split}.parquet")
    assert key["evaluation"] == digest(Path(__file__))
    return key


def choose():
    locked = {}
    totals = {}
    for seed, arm, epoch in KEYS:
        name = identifier(seed, arm, epoch)
        folder = OUT / name
        path = checkpoint(seed, arm, epoch)
        meta = check_result(folder, "selection", path)
        df = pd.read_parquet(folder / "selection.parquet", columns=["cost_wei"])
        assert int(df.cost_wei.sum()) == meta["total_wei"]
        totals[name] = meta["total_wei"]
        locked[name] = digest(folder / "selection.json")
    choices = {
        f"s{s}/{a}": min(EPOCHS, key=lambda e: (totals[identifier(s, a, e)], e))
        for s in SEEDS
        for a in ARMS
    }
    return dict(
        selected=choices,
        total_wei=totals,
        validation_sha256=locked,
        audit=digest(OUT / "audit.json"),
        protocol=digest(OUT / "plan.json"),
        training={str(s): digest(OUT / f"s{s}/trajectory.json") for s in SEEDS},
    )


def probabilities(seq, static, n, path):
    for start in range(0, n, 65536):
        end = min(start + 65536, n)
        ids = np.arange(start + 19, end + 19)
        p = predict_encoder(seq, static, ids, path, device="cpu").astype(float)
        p /= p.sum(1, keepdims=True)
        yield slice(start, end), p


def train_kernel(blocks, tr, data, path, folder):
    assert len(tr) == N and len(data["sequence"]) == N + 20
    tx = np.empty((N + 1, 2))
    for sl, p in probabilities(data["sequence"], data["static"], N + 1, path):
        tx[sl] = signals(p, data["means"])
    model = fit(blocks, tr, tx, n1=64)
    assert sum(k["counts"].sum() for k in model["kernels"]) == N
    np.testing.assert_array_equal(
        model["price_cuts"],
        np.quantile(blocks.base_fee_per_gas.to_numpy()[tr + 1], [0.25, 0.5, 0.75]),
    )
    with gzip.GzipFile(
        filename=str(folder / "kernel.pkl.gz"), mode="wb", compresslevel=1, mtime=0
    ) as stream:
        pickle.dump(model, stream, protocol=5)
    return model


def kernel_scores(model, state, y):
    laws, marks, _ = [
        np.concatenate(a) for a in zip(*(distribution(k) for k in model["kernels"]), strict=True)
    ]
    return np.column_stack([crps(laws[:, h], marks, state, y[:, h]) for h in range(4)])


def compare_fixed(frame, path, role):
    ref = path.parent / f"{path.stem}_{role}"
    meta = checked(ref / "manifest.json")
    assert digest(path) == meta["checkpoint_sha256"]
    assert digest(ref / "decisions.parquet") == meta["files"]["decisions.parquet"]
    old = pd.read_parquet(ref / "decisions.parquet").tail(len(frame)).reset_index(drop=True)
    pd.testing.assert_frame_equal(frame, old, check_exact=True)


def evaluate(split, fixed_only=False):
    torch.set_num_threads(2)
    if split == "replay":
        if read(OUT / "selection.json") != choose():
            raise ValueError("Historical replay requires unchanged validation lock")
        role = "testing"
    elif split == "selection":
        role = "validation"
    else:
        raise ValueError(split)
    todo = []
    for key in KEYS:
        if fixed_only and key[1] != "fixed":
            continue
        path = checkpoint(*key)
        folder = OUT / identifier(*key)
        if (folder / f"{split}.json").exists():
            check_result(folder, split, path)
        else:
            todo.append((key, path, folder))
    if todo:
        blocks = get_blocks(role)
        tr = training_rows(blocks, "full")
        rows = rows_for(blocks, split)
        all_rows = paper_origins(blocks, role)
        np.testing.assert_array_equal(rows, all_rows[-len(rows) :])
        outcomes = role_outcomes(blocks, all_rows, role)
        audit = checked(OLD / f"audit_{role}.json")
        rolling = outcomes.rolling_offset.to_numpy()
        assert audit["native_rolling_offset_mismatches"] == 0
        assert audit["native_rolling_total_wei"] == int(
            outcomes[FEE].to_numpy()[np.arange(len(outcomes)), rolling - 1].sum()
        )
        assert (
            digest(FROZEN / f"rolling_{role}.npy")
            == checked(fixed(2026, 18).parent / f"e018_{role}/manifest.json")[
                "rolling_reference_sha256"
            ]
        )
        records = outcomes.tail(len(rows)).reset_index(drop=True)
        data = get_training("full")
        y = future_fullness(blocks, rows)
        a = donors.observed(data, y)
        d = np.load(OUT / "D.npy")
        assert digest(OUT / "D.npy") == read(OUT / "audit.json")["cache"]["D.npy"]
        seq, static = design(blocks, all_rows[0], all_rows[-1] + 3)
        if split == "selection":
            guide = np.load(OUT / "guide.npy")
        for (seed, arm, epoch), path, folder in todo:
            folder.mkdir(parents=True, exist_ok=True)
            kp = folder / "kernel.pkl.gz"
            if split == "selection":
                model = train_kernel(blocks, tr, data, path, folder)
            else:
                check_result(folder, "selection", path)
                with gzip.open(kp, "rb") as stream:
                    model = pickle.load(stream)
            probs = np.empty((len(all_rows) + 3, 64))
            for sl, p in probabilities(seq, static, len(probs), path):
                probs[sl] = p
            guide_mean = None
            if split == "selection":
                guide_mean = float(donors.score(probs[: len(guide)], guide, d).mean())
                if arm == "adaptive":
                    actual = read(path.parent / "trajectory.json")["curve"][epoch - 18][
                        "guide_crps"
                    ]
                    assert abs(actual - guide_mean) < 1e-10
            weights = probs[-len(rows) - 3 :]
            vx = signals(weights, data["means"])
            frame, forecast, metrics, _ = score(blocks, rows, vx, model, records, None)
            if arm == "fixed":
                compare_fixed(frame, path, role)
            kernel = kernel_scores(model, frame.kernel_cell.to_numpy(), y)
            np.testing.assert_allclose(kernel.mean(0), forecast.crps, atol=1e-12, rtol=0)
            frame["kernel_crps"] = kernel.mean(1)
            frame["encoder_crps"] = donors.score(weights[:-3], a, d)
            dest = folder / f"{split}.parquet"
            frame.to_parquet(dest, compression="zstd", index=False)
            meta = dict(
                checkpoint=digest(path),
                source=str(path.relative_to(ROOT)),
                kernel=digest(kp),
                decisions=digest(dest),
                evaluation=digest(Path(__file__)),
                train_n=len(tr),
                n=len(rows),
                guide_crps=guide_mean,
                encoder_crps=float(frame.encoder_crps.mean()),
                kernel_crps=float(frame.kernel_crps.mean()),
                total_wei=metrics["total_wei"],
                matched_fixed_rows=len(rows) if arm == "fixed" else None,
                integer_fallbacks=metrics["integer_fallbacks"],
            )
            lock(folder / f"{split}.json", meta)
            print(split, seed, arm, epoch, len(rows), metrics["cost_wei"], flush=True)
            del weights, probs, frame, model
    if split == "selection" and not fixed_only:
        selection = choose()
        lock(OUT / "selection.json", selection)
        print("Locked", selection["selected"], flush=True)


if __name__ == "__main__":
    task = sys.argv[1]
    evaluate("selection" if task == "fixed" else task, task == "fixed")
