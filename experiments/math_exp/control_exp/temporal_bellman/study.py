"""Score registered folds, refit exactly one nominee and replay its frozen policy once."""

import argparse
import json
import pickle
import platform
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..distributional_bellman.combination import immediate
from ..paper_ml_features import future_fullness
from ..paper_ml_paths import fee_paths
from ..paper_timing_cohort import DATASET_ID, DATASET_SHA256, paper_origins
from . import data, diagnostics, encoders, evaluation, kernel, kernel_diagnostics, train

OUT, ROOT = data.OUTPUT, data.ROOT


def now():
    return datetime.now(UTC).isoformat()


def read(path):
    return json.loads(path.read_text())


def store(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def hashes(paths):
    return {str(p.relative_to(ROOT)): data.digest(p) for p in sorted(set(paths))}


def check_files(record):
    for name, checksum in record.items():
        if data.digest(ROOT / name) != checksum:
            raise ValueError(f"Evidence changed: {name}")


def details(model):
    if model == "mlp":
        return dict(model=model, arch="mlp", loss="original", lag=20)
    arch, loss, length = model.split("_")
    return dict(model=model, arch=arch, loss=loss, lag=int(length[1:]))


def weights(blocks, rows, inputs, checkpoint, reference):
    if checkpoint is None:
        return data.reference_probabilities(blocks, rows, reference)
    return encoders.predict_encoder(*inputs, rows, checkpoint)


def prefix_signals(blocks, rows, inputs, checkpoint, ref):
    heights = np.arange(rows[0], rows[-1] + 2)
    return np.concatenate(
        [
            kernel.signals(weights(blocks, part, inputs, checkpoint, ref), ref["library"]["means"])
            for part in np.array_split(heights, (len(heights) + 65535) // 65536)
        ]
    )


def measures(actual, frame):
    chosen = frame.offset.to_numpy().astype(int) - 1
    paid = actual[np.arange(len(actual)), chosen]
    return dict(
        n=len(paid),
        cost_sum_wei=int(paid.sum()),
        cost_wei=float(paid.mean()),
        accuracy=float(np.mean(chosen == actual.argmin(1))),
        regret_wei=float(np.mean(paid - actual.min(1))),
        saving_pct=float(100 * np.mean((actual[:, 0] - paid) / actual[:, 0])),
        stop_counts=np.bincount(chosen, minlength=5).tolist(),
    )


def assess(split, models):
    train.contract()
    if (OUT / "freeze.json").exists():
        raise ValueError("Selection closed")
    blocks = data.read_role("training")
    rows, ev = data.folds(blocks)[split]
    inputs = data.network_inputs(blocks)
    ref, labels = data.prefix_codebook(blocks, rows)
    lib = ref["library"]
    stats = diagnostics.donor_statistics(lib["means"], lib["paths"], labels)
    next_prices = immediate(blocks, rows)
    cuts = np.quantile(next_prices, [0.25, 0.5, 0.75])
    fees = fee_paths(blocks, ev)
    np.testing.assert_array_equal(fees[:, 0], immediate(blocks, ev))
    band = np.searchsorted(cuts, fees[:, 0])
    truth = future_fullness(blocks, ev)
    extended = np.arange(ev[0], ev[-1] + 4)
    output = OUT / "results" / split
    output.mkdir(parents=True, exist_ok=True)
    for model in models:
        cfg = details(model)
        grids = [32, 64]
        if split == "development":
            nominee = read(OUT / "nomination.json")
            if model not in ("mlp", nominee["model"]):
                raise ValueError("Unregistered development candidate")
            grids = [nominee["n1"]]
        checkpoint = None if model == "mlp" else (OUT / "checkpoints" / split / (model + ".pt"))
        if checkpoint:
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
            if (
                state["epoch"] != train.contract()["epochs"]
                or state["config"]["arch"] != cfg["arch"]
                or state["contract"]["loss"] != cfg["loss"]
                or state["config"]["lag"] != cfg["lag"]
            ):
                raise ValueError("Incomplete or wrong encoder checkpoint")
            del state
        owner = output / model
        owner.mkdir(exist_ok=True)
        tx = prefix_signals(blocks, rows, inputs, checkpoint, ref)
        probs = weights(blocks, extended, inputs, checkpoint, ref)
        vx = kernel.signals(probs, lib["means"])
        forecasts = diagnostics.forecast_diagnostics(
            probs[: len(ev)], lib["means"], truth, band, statistics=stats
        )
        del probs
        for key, tab in forecasts.items():
            tab.to_csv(owner / (key + ".csv"), index=False)
        crps = forecasts["marginal"].query("price_band == 'all'").crps_midpoint40.mean()
        for grid in grids:
            dest = output / f"{model}_g{grid}"
            dest.mkdir(exist_ok=True)
            law = kernel.fit(blocks, rows, tx, grid)
            frame, q = kernel.replay(blocks, ev, vx, law)
            np.testing.assert_array_equal(frame.parent_height, blocks.block_number.to_numpy()[ev])
            frame.to_parquet(dest / "actions.parquet", index=False)
            diag = diagnostics.decision_diagnostics(fees, q, cuts, frame.offset.to_numpy())
            diag.to_csv(dest / "margins.csv", index=False)
            selected = fees[np.arange(len(ev)), frame.offset.to_numpy() - 1]
            pd.DataFrame(
                dict(day=blocks.timestamp.to_numpy()[ev] // 86400, cost_wei=selected)
            ).groupby("day").cost_wei.agg(["sum", "count", "mean"]).to_csv(dest / "daily.csv")
            if split == "development":
                for key, tab in kernel_diagnostics.summarize(blocks, rows, ev, tx, vx, law).items():
                    tab.to_csv(dest / (key + ".csv"), index=False)
            score = dict(
                split=split,
                **cfg,
                n1=grid,
                crps=float(crps),
                **measures(fees, frame),
                fit_n=len(rows),
                first_height=int(frame.parent_height.iloc[0]),
                last_height=int(frame.parent_height.iloc[-1]),
                fit_last_height=int(blocks.block_number.iloc[rows[-1]]),
                checkpoint_sha256=data.digest(checkpoint)
                if checkpoint
                else "verified archived prefix",
                actions_sha256=data.digest(dest / "actions.parquet"),
            )
            store(dest / "score.json", score)
            print(split, model, grid, score["cost_wei"], flush=True)


def freeze():
    if (OUT / "freeze.json").exists():
        return verify()
    reg = train.contract()
    from .selection import select

    cfg = select("nominate")
    if not (OUT / "results/development/paired.csv").is_file():
        raise ValueError("Missing matched development comparison")
    for name in (cfg["winner"], f"mlp_g{cfg['n1']}"):
        record = read(OUT / "results/development" / name / "score.json")
        if record["n"] != 295317 or record["split"] != "development":
            raise ValueError("Missing complete independent development")
    blocks = data.read_role("training")
    rows = paper_origins(blocks, "training")
    inputs = data.network_inputs(blocks)
    ref, labels = data.prefix_codebook(blocks, rows)
    checkpoint = train.fit_one(
        blocks, rows, inputs, ref, labels, "full", cfg["arch"], cfg["loss"], cfg["lag"]
    )
    x = prefix_signals(blocks, rows, inputs, checkpoint, ref)
    law = kernel.fit(blocks, rows, x, cfg["n1"])
    b = immediate(blocks, rows)
    policy = OUT / "kernel.pkl"
    with policy.with_suffix(".tmp").open("wb") as stream:
        pickle.dump(law, stream, protocol=5)
    policy.with_suffix(".tmp").replace(policy)
    means = OUT / "donor_means.npy"
    np.save(means, ref["library"]["means"])
    pkg = Path(__file__).parent
    controls = ROOT / "experiments/math_exp/control_exp"
    paths = [
        *pkg.glob("*.py"),
        policy,
        means,
        checkpoint,
        OUT / "preregistration.json",
        ROOT / reg["protocol"],
        OUT / "lag_gate.json",
        OUT / "ranking.csv",
        OUT / "nomination.json",
        *(p for p in (OUT / "results").rglob("*") if p.is_file()),
        *(OUT / "checkpoints").rglob("*.pt"),
        ROOT / "docs/math_dev/conferma_encoder_temporale_2027.md",
        OUT.parent / "continuation_bellman/freeze.json",
        OUT.parent / "continuation_bellman/replay.json",
        *(
            controls / s
            for s in [
                "distributional_bellman/research_kernel.py",
                "distributional_bellman/combination.py",
                "distributional_bellman/sequential.py",
                "distributional_bellman/tree.py",
                "continuation_bellman/backward.py",
                "continuation_bellman/evaluation.py",
                "paper_timing_cohort.py",
                "paper_ml_paths.py",
                "paper_ml_features.py",
                "paper_ml_prototypes.py",
                "stopping_metrics.py",
            ]
        ),
        OUT.parent / "distributional_bellman/fit_64.pkl",
        OUT.parent / "distributional_bellman/labels_64.npy",
    ]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    lock = dict(
        utc=now(),
        winner=cfg["winner"],
        config={k: cfg[k] for k in ("arch", "loss", "model", "lag", "n1")},
        checkpoint=str(checkpoint.relative_to(OUT)),
        policy=policy.name,
        means=means.name,
        training_n=len(rows),
        epochs=state["epoch"],
        seed=reg["seed"],
        device=state["contract"]["device"],
        parameters=sum(v.numel() for v in state["model"].values()),
        train_seconds=sum(e["seconds"] for e in state["history"]),
        corpus_id=DATASET_ID,
        corpus_sha256=DATASET_SHA256,
        python=platform.python_version(),
        torch=str(torch.__version__),
        price_cuts=law["price_cuts"].tolist(),
        tail_cuts=np.quantile(b, [0.95, 0.99]).tolist(),
        fullness_cuts=np.quantile(
            2 * (blocks.gas_used / blocks.gas_limit).to_numpy()[rows], [1 / 3, 2 / 3]
        ).tolist(),
        sha256=hashes(paths),
    )
    store(OUT / "freeze.json", lock)
    return lock


def verify():
    lock = read(OUT / "freeze.json")
    check_files(lock["sha256"])
    return lock


def infer_frozen(blocks, rows):
    lock = verify()
    if rows[0] < lock["config"]["lag"]:
        raise ValueError("Missing predecessor for oldest interval in encoder history")
    with (OUT / lock["policy"]).open("rb") as stream:
        law = pickle.load(stream)
    means = np.load(OUT / lock["means"])
    p = encoders.predict_encoder(
        *data.network_inputs(blocks), np.arange(rows[0], rows[-1] + 4), OUT / lock["checkpoint"]
    )
    return kernel.replay(blocks, rows, kernel.signals(p, means), law)


def historical():
    lock = verify()
    dest = OUT / "historical"
    if dest.exists():
        receipt = read(dest / "replay.json")
        if receipt["freeze_sha256"] != data.digest(OUT / "freeze.json"):
            raise ValueError("Replay does not match freeze")
        check_files(receipt["sha256"])
        return
    blocks = data.read_role("testing", OUT / "freeze.json")
    rows = paper_origins(blocks, "testing")
    frame, q = infer_frozen(blocks, rows)
    fees = fee_paths(blocks, rows)
    np.testing.assert_array_equal(immediate(blocks, rows), fees[:, 0])
    heights = blocks.block_number.to_numpy()[rows]
    np.testing.assert_array_equal(frame.parent_height, heights)
    when = blocks.timestamp.to_numpy()[rows]
    full = 2 * (blocks.gas_used / blocks.gas_limit).to_numpy()[rows]
    actions, tables = evaluation.score_historical(
        heights,
        when,
        fees,
        frame.offset.to_numpy(),
        full,
        price_cuts=lock["price_cuts"],
        fullness_cuts=lock["fullness_cuts"],
        tail_cuts=lock["tail_cuts"],
        freeze=OUT / "freeze.json",
    )
    tables["margins"] = diagnostics.decision_diagnostics(
        fees, q, lock["price_cuts"], frame.offset.to_numpy()
    )
    for col in ("expected_wei", "root_margin_wei", "root_bound_wei", "integer_fallbacks"):
        actions[col] = frame[col].to_numpy()
    for j in range(4):
        actions[f"q{5 - j}_step{j + 1}_wei"] = q[:, j]
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        stage = Path(directory) / "historical"
        stage.mkdir()
        actions.to_parquet(stage / "actions.parquet", index=False)
        for key, table in tables.items():
            table.to_csv(stage / (key + ".csv"), index=False)
        files = {str((dest / p.name).relative_to(ROOT)): data.digest(p) for p in stage.iterdir()}
        store(
            stage / "replay.json",
            dict(
                utc=now(),
                winner=lock["winner"],
                n=len(rows),
                first_height=int(heights[0]),
                last_height=int(heights[-1]),
                freeze_sha256=data.digest(OUT / "freeze.json"),
                sha256=files,
            ),
        )
        stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["score", "freeze", "historical"])
    parser.add_argument("--split", choices=["fold1", "fold2", "development"])
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "score":
        if (OUT / "freeze.json").exists():
            raise ValueError("Selection closed")
        assess(args.split, args.models)
    elif args.stage == "freeze":
        freeze()
    else:
        historical()
