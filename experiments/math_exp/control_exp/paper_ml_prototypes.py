"""Estensione esplorativa del timing: prototipi appresi dalle sole quattro fullness future."""

import argparse
import json
import os
import pickle
import subprocess
import tempfile
from pathlib import Path

import numpy as np

CFG = {
    "clusters": 32,
    "cluster_stride": 3,
    "cluster_batch": 4096,
    "n_init": 3,
    "cluster_max_iter": 100,
    "periods_seconds": [60, 300],
    "hidden": [96, 64],
    "epochs": 18,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "batch": 2048,
    "aux_mse_weight": 0.25,
    "seed": 2026,
    "clip_sd": 8,
}


def cluster_worker(work):
    from sklearn import __version__
    from sklearn.cluster import MiniBatchKMeans
    from threadpoolctl import threadpool_limits

    y = np.load(work / "y.npy")
    km = MiniBatchKMeans(
        n_clusters=CFG["clusters"],
        batch_size=CFG["cluster_batch"],
        n_init=CFG["n_init"],
        max_iter=CFG["cluster_max_iter"],
        random_state=CFG["seed"],
    )
    with threadpool_limits(limits=2):
        km.fit(y[:: CFG["cluster_stride"]])
        np.save(work / "labels.npy", km.predict(y).astype("u1"))
    np.save(work / "centers.npy", km.cluster_centers_)
    (work / "sklearn.txt").write_text(__version__)


def inputs(blocks, rows):
    from .paper_ml_features import features

    x = features(blocks, rows)
    ts = blocks.timestamp.to_numpy()[rows]
    extra = []
    for seconds in CFG["periods_seconds"]:
        angle = 2 * np.pi * (ts % seconds) / seconds
        extra.extend((np.sin(angle), np.cos(angle)))
    return np.concatenate([x, *(v[:, None] for v in extra)], axis=1, dtype=np.float32)


def donor_library(y, fees, labels):
    from .paper_ml_paths import GRID

    counts = np.bincount(labels, minlength=CFG["clusters"])
    if np.any(counts == 0) or len(counts) != CFG["clusters"]:
        raise ValueError("Prototipo senza donatori di training")
    means, relative, cdfs = [], [], []
    hits = {k: [] for k in range(2, 6)}
    for i in range(len(counts)):
        chosen = labels == i
        paths, prices = y[chosen], fees[chosen]
        means.append(paths.mean(axis=0, dtype=np.float64))
        relative.append((prices / prices[:, [0]]).mean(axis=0))
        cdfs.append(np.column_stack([(paths <= t).mean(axis=0) for t in GRID]))
        for k in hits:
            first = prices[:, :k].argmin(axis=1)
            hits[k].append(np.bincount(first, minlength=k) / len(paths))
    return dict(
        prior=counts / counts.sum(),
        means=np.array(means),
        relative=np.array(relative),
        cdfs=np.array(cdfs),
        hits={k: np.array(v) for k, v in hits.items()},
    )


def train(blocks, out):
    import torch
    from torch import nn
    from torch.nn import functional as F

    from .inclusion_boosting import _external_python
    from .paper_ml_features import feature_names, future_fullness
    from .paper_ml_paths import fee_paths
    from .paper_timing_cohort import DATASET_SHA256, PAPER_WINDOWS, paper_origins
    from .paper_timing_ml import digest, write_json

    rows = paper_origins(blocks, "training")
    assert rows[-1] + 5 < paper_origins(blocks, "validation")[0] - 19
    names = feature_names() + [
        f"{fun}_{period}s" for period in CFG["periods_seconds"] for fun in ("sin", "cos")
    ]
    info = dict(
        config=CFG,
        features=names,
        cohorts=PAPER_WINDOWS,
        dataset_sha256=DATASET_SHA256,
        training_n=len(rows),
        source_sha256=digest(Path(__file__)),
        torch=torch.__version__,
        selection=(
            "Minimo gap rolling fra hit e fee (parità: fee). Test ammesso solo se gap strettamente "
            "inferiore a KAIROS e alla MLP primaria fee su validation."
        ),
    )
    write_json(out / "prototype_protocol.json", info)
    y = future_fullness(blocks, rows).astype("f4")
    with tempfile.TemporaryDirectory(prefix="kairos-trajectory-") as name:
        work = Path(name)
        np.save(work / "y.npy", y)
        subprocess.run(
            [_external_python(), str(Path(__file__).resolve()), "--cluster-dir", name],
            check=True,
            env={**os.environ, "LOKY_MAX_CPU_COUNT": "2"},
        )
        labels = np.load(work / "labels.npy")
        centers = np.load(work / "centers.npy")
        sklearn_version = (work / "sklearn.txt").read_text()
    lib = donor_library(y, fee_paths(blocks, rows), labels)
    features = torch.from_numpy(inputs(blocks, rows))
    torch.set_num_threads(2)
    scale, loc = torch.std_mean(features, dim=0, correction=0)
    scale = torch.where(scale > 0, scale, 1.0)
    features.sub_(loc).div_(scale).clamp_(-CFG["clip_sd"], CFG["clip_sd"])
    torch.manual_seed(CFG["seed"])
    targets, groups = torch.from_numpy(y), torch.from_numpy(labels.astype("i8"))
    d1, d2 = CFG["hidden"]
    n = CFG["clusters"]
    model = nn.Sequential(
        nn.Linear(features.shape[1], d1),
        nn.ReLU(),
        nn.Linear(d1, d2),
        nn.ReLU(),
        nn.Linear(d2, n + 4),
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=CFG["learning_rate"], weight_decay=CFG["weight_decay"]
    )
    shuffle = torch.Generator().manual_seed(CFG["seed"])
    for epoch in range(CFG["epochs"]):
        for idx in torch.randperm(len(features), generator=shuffle).split(CFG["batch"]):
            prediction = model(features[idx])
            loss = F.cross_entropy(prediction[:, :n], groups[idx]) + CFG[
                "aux_mse_weight"
            ] * F.mse_loss(2 * prediction[:, n:].sigmoid(), targets[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        print(f"Epoca {epoch + 1}/{CFG['epochs']}", flush=True)
    if not all(torch.isfinite(v).all() for v in model.parameters()):
        raise ArithmeticError("Pesi non finiti")
    with (out / "prototype_fit.pkl").open("wb") as stream:
        pickle.dump(
            dict(model=model.eval(), loc=loc, scale=scale, centers=centers, library=lib),
            stream,
            protocol=5,
        )
    write_json(
        out / "prototype_fit.json",
        dict(
            counts=np.bincount(labels).tolist(),
            sklearn=sklearn_version,
            centers=centers.tolist(),
            fit_sha256=digest(out / "prototype_fit.pkl"),
        ),
    )


def score(blocks, out, role):
    import pandas as pd
    import torch

    from .paper_ml_features import future_fullness
    from .paper_ml_paths import decode, fee_paths, forecast_scores
    from .paper_timing_cohort import paper_origins
    from .paper_timing_metrics import paired_intervals, rolling_offsets, timing_metrics
    from .paper_timing_ml import digest, write_json

    lockpath = out / "prototype_selection.json"
    hashes = {
        p.name: digest(p)
        for p in (out / "prototype_fit.pkl", out / "prototype_protocol.json", Path(__file__))
    }
    if role == "testing":
        lock = json.loads(lockpath.read_text())
        if not lock["eligible"] or lock["hashes"] != hashes:
            raise ValueError("Il protocollo non ammette il test del prototipo con questo fit")
    rows = paper_origins(blocks, role)
    ext = np.arange(rows[0], rows[-1] + 4)
    with (out / "prototype_fit.pkl").open("rb") as stream:
        fit = pickle.load(stream)
    torch.set_num_threads(2)
    x = (
        torch.from_numpy(inputs(blocks, ext))
        .sub_(fit["loc"])
        .div_(fit["scale"])
        .clamp_(-CFG["clip_sd"], CFG["clip_sd"])
    )
    with torch.inference_mode():
        p = torch.cat(
            [fit["model"](batch)[:, : CFG["clusters"]].softmax(1) for batch in x.split(8192)]
        ).numpy()
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)
    y, fees = future_fullness(blocks, rows), fee_paths(blocks, rows)
    heads = np.arange(len(rows))
    decisions = pd.DataFrame({"parent_height": blocks.block_number.to_numpy()[rows]})
    refs = pd.read_parquet(
        out / f"decisions_{role}.parquet",
        columns=["parent_height", "kairos_published_rolling", "network_fee_rolling"],
    )
    np.testing.assert_array_equal(refs.parent_height, decisions.parent_height)
    scores, forecasts = [], []
    for name, probabilities in [
        ("prototype", p),
        ("prototype_unconditional", np.broadcast_to(fit["library"]["prior"], p.shape)),
    ]:
        for rec in forecast_scores(probabilities[: len(rows)], fit["library"], y):
            forecasts.append(dict(role=role, model=name, **rec))
        for objective, actions in decode(probabilities, fit["library"]).items():
            for mode, offsets in [
                ("rolling", rolling_offsets(actions, heads)),
                ("one_shot", actions[5][: len(rows)]),
            ]:
                decisions[f"{name}_{objective}_{mode}"] = offsets
                scores.append(
                    dict(
                        role=role,
                        model=name,
                        objective=objective,
                        mode=mode,
                        n=len(rows),
                        **timing_metrics(fees, offsets),
                    )
                )
    table = pd.DataFrame(scores)
    winner = (
        table.query("model=='prototype' and mode=='rolling'")
        .sort_values(["over_optimum_pct", "objective"])
        .iloc[0]
    )
    if role == "validation":
        baseline = {c: timing_metrics(fees, refs[c])["over_optimum_pct"] for c in refs.columns[1:]}
        eligible = bool(winner.over_optimum_pct < min(baseline.values()))
        write_json(
            lockpath,
            dict(
                objective=winner.objective,
                gap=winner.over_optimum_pct,
                benchmarks=baseline,
                eligible=eligible,
                hashes=hashes,
            ),
        )
        objective = winner.objective
    else:
        objective = lock["objective"]
    intervals = []
    for ref in refs.columns[1:]:
        frame = paired_intervals(
            fees,
            decisions[f"prototype_{objective}_rolling"],
            refs[ref],
            blocks.timestamp.to_numpy()[rows] // 86400,
            resamples=5000,
        )
        intervals.append(frame.assign(role=role, objective=objective, reference=ref))
    pd.concat(intervals).to_csv(out / f"prototype_paired_{role}.csv", index=False)
    pd.DataFrame(forecasts).to_csv(out / f"prototype_forecast_{role}.csv", index=False)
    table.to_csv(out / f"prototype_scores_{role}.csv", index=False)
    decisions.to_parquet(out / f"prototype_decisions_{role}.parquet", index=False)
    print(table.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--stage", choices=["train-validation", "validation", "testing"], default="train-validation"
    )
    args = parser.parse_args()
    if args.cluster_dir:
        cluster_worker(args.cluster_dir)
        return
    from .paper_timing_cohort import load_paper_blocks
    from .paper_timing_ml import OUT, ROOT

    blocks = load_paper_blocks(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "train-validation":
        train(blocks, OUT)
    score(blocks, OUT, "testing" if args.stage == "testing" else "validation")


if __name__ == "__main__":
    main()
