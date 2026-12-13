"""Esperimento riproducibile sul timing Ethereum K=5. Eseguire come modulo dalla radice."""

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .inclusion_boosting import _external_python
from .paper_ml_features import feature_names, features, future_fullness
from .paper_ml_paths import decode, fee_paths, forecast_scores, path_classes, summarize_paths
from .paper_ml_transport import transport_check
from .paper_timing_cohort import DATASET_SHA256, PAPER_WINDOWS, load_paper_blocks, paper_origins
from .paper_timing_metrics import paired_intervals, rolling_offsets, timing_metrics

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
OUT = ROOT / "outputs/control_exp/paper_timing_ml"
MODELS = ("forest", "boost", "network", "network_fullness")
STRIDE = 3


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def workers(role, data, out):
    def run(model):
        interpreter = sys.executable if model.startswith("network") else _external_python()
        command = [
            interpreter,
            "-m",
            "experiments.math_exp.control_exp.paper_ml_worker",
            model,
            role,
            str(data),
            str(out),
        ]
        print(role, model, flush=True)
        subprocess.run(
            command,
            cwd=ROOT,
            check=True,
            env={
                **os.environ,
                "PYTHONPATH": f"{ROOT}:{ROOT / 'src'}",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "2",
                "VECLIB_MAXIMUM_THREADS": "1",
                "MKL_NUM_THREADS": "2",
            },
        )

    # Due fit simultanei per contenere RAM e thread nativi anche sul portatile.
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, ("network", "boost", "network_fullness", "forest")))


def train(blocks, data, out):
    rows = paper_origins(blocks, "training")[::STRIDE]
    assert rows[-1] + 5 < paper_origins(blocks, "validation")[0] - 19
    x, y = features(blocks, rows), future_fullness(blocks, rows)
    fees = fee_paths(blocks, rows)
    masks = path_classes(y, fees)
    np.save(data / "x_training.npy", x)
    np.save(data / "y.npy", y)
    libraries = {}
    for kind, labels in masks.items():
        np.save(data / f"{kind}.npy", labels)
        libraries[kind] = summarize_paths(y, fees, labels)
    with (out / "libraries.pkl").open("wb") as stream:
        pickle.dump(libraries, stream, protocol=5)
    info = {
        "dataset_sha256": DATASET_SHA256,
        "cohorts": PAPER_WINDOWS,
        "features": feature_names(),
        "train_stride": STRIDE,
        "train_rows": len(rows),
        "models": MODELS,
        "classes_train": {k: np.bincount(v).tolist() for k, v in masks.items()},
        "selection": "Minore over_optimum_pct in validation fra ML fee rolling, parità alfabetica.",
        "primary": "Delta risparmio medio vs KAIROS rolling sul periodo storico.",
        "secondary": "Stesso modello con regola hit, accuracy, macro-F1, CRPS e one-shot.",
        "bootstrap": {"seed": 2026, "resamples": 5000, "primary_cluster": "UTC day"},
        "train_fingerprints": {
            f.name: digest(f)
            for f in [
                HERE / name
                for name in (
                    "paper_ml_features.py",
                    "paper_ml_worker.py",
                    "paper_ml_paths.py",
                    "paper_ml_boost.py",
                    "paper_ml_forest.py",
                    "paper_ml_network.py",
                )
            ]
        },
    }
    write_json(out / "protocol.json", info)
    del x, y, fees
    workers("training", data, out)


def reference_actions(role, rows, out):
    from .paper_kairos_inference import _input_fingerprints, kairos_actions, load_kairos_actions

    first, last = PAPER_WINDOWS[role]
    if role == "testing":
        frame = load_kairos_actions(ROOT, OUT.parent / "paper_timing")
    else:
        path = out / "kairos_validation.parquet"
        meta = path.with_suffix(".json")
        assets = _input_fingerprints(ROOT)
        saved = json.loads(meta.read_text()) if meta.exists() else {}
        if (
            saved.get("inputs_sha256") == assets
            and path.exists()
            and saved["actions_sha256"] == digest(path)
        ):
            frame = pd.read_parquet(path)
        else:
            import torch

            torch.set_num_threads(2)
            frame = kairos_actions(ROOT, first, last)
            frame.to_parquet(path, index=False)
            write_json(
                meta,
                {
                    "inputs_sha256": assets,
                    "actions_sha256": digest(path),
                    "first_parent": first,
                    "last_parent": last,
                },
            )
    np.testing.assert_array_equal(frame.parent_block, np.arange(first, last + 4))
    predictions = {}
    for k in range(2, 6):
        actions = frame[f"action_k{k}"]
        n = len(rows) + 5 - k
        if actions.iloc[:n].isna().any() or actions.iloc[n:].notna().any():
            raise ValueError(f"Copertura del benchmark errata per K={k}")
        predictions[k] = actions.iloc[:n].to_numpy(dtype=np.int8) + 1
    return predictions


def score(role, blocks, data, out):
    rows = paper_origins(blocks, role)
    extended = np.arange(rows[0], rows[-1] + 4)
    indices = np.arange(len(rows))
    dates = pd.to_datetime(blocks.timestamp.to_numpy()[rows], unit="s", utc=True)
    daily_indices = pd.Series(indices).groupby(dates.strftime("%Y-%m-%d")).indices
    np.save(data / f"x_{role}.npy", features(blocks, extended))
    workers(role, data, out)
    # Si aprono i target di scoring solo dopo la predizione di tutti i modelli.
    y = future_fullness(blocks, rows)
    fees = fee_paths(blocks, rows)
    with (out / "libraries.pkl").open("rb") as stream:
        libraries = pickle.load(stream)
    records, daily, forecasts, clustered = [], [], [], []
    decisions = pd.DataFrame(
        {
            "parent_height": blocks.block_number.to_numpy()[rows],
            "timestamp_utc_s": blocks.timestamp.to_numpy()[rows],
        }
    )
    for j in range(5):
        decisions[f"base_plus_{j + 1}_wei"] = fees[:, j]

    def evaluate(model, objective, pred):
        policies = {"one_shot": pred[5][: len(rows)], "rolling": rolling_offsets(pred, indices)}
        for mode, actions in policies.items():
            decisions[f"{model}_{objective}_{mode}"] = actions
            key = dict(role=role, model=model, objective=objective, mode=mode)
            records.append({**key, "n": len(rows), **timing_metrics(fees, actions)})
            for date, part in daily_indices.items():
                daily.append(
                    {
                        **key,
                        "date": date,
                        "n": len(part),
                        **timing_metrics(fees[part], actions[part]),
                    }
                )

    evaluate("kairos", "published", reference_actions(role, rows, out))
    for model in ("unconditional", *MODELS):
        lib = libraries["sign" if model == "network_fullness" else "record"]
        if model == "unconditional":
            p = np.broadcast_to(lib["prior"], (len(extended), 16)).copy()
        else:
            p = np.load(data / f"{model}_{role}.npy")
        for item in forecast_scores(p[: len(rows)], lib, y):
            forecasts.append(dict(role=role, model=model, **item))
        for objective, pred in decode(p, lib).items():
            evaluate(model, objective, pred)
    for model in MODELS:
        for objective in ("fee", "hit"):
            candidate = decisions[f"{model}_{objective}_rolling"]
            for ref in ("kairos", "unconditional"):
                ref_action = decisions[
                    "kairos_published_rolling"
                    if ref == "kairos"
                    else f"unconditional_{objective}_rolling"
                ]
                # Le finestre a cinque blocchi si sovrappongono. Si campionano periodi interi.
                for unit, period in (("day", 86400), ("hour", 3600)):
                    stats = paired_intervals(
                        fees,
                        candidate,
                        ref_action,
                        decisions.timestamp_utc_s // period,
                        resamples=5000,
                    )
                    clustered.extend(
                        stats.assign(
                            role=role, model=model, objective=objective, reference=ref, cluster=unit
                        ).to_dict("records")
                    )
    decisions.to_parquet(out / f"decisions_{role}.parquet", index=False)
    for name, result in (
        ("forecast", forecasts),
        ("scores", records),
        ("daily", daily),
        ("paired", clustered),
    ):
        pd.DataFrame(result).to_csv(out / f"{name}_{role}.csv", index=False)
    return pd.DataFrame(records)


def frozen_files(out):
    files = [out / "protocol.json", out / "libraries.pkl", out / "scores_validation.csv"]
    files.extend(out / f"{model}.pkl" for model in MODELS)
    sources = json.loads((out / "protocol.json").read_text())["train_fingerprints"]
    for name, fingerprint in sources.items():
        if digest(HERE / name) != fingerprint:
            raise ValueError(f"Sorgente cambiato dopo training: {name}")
    files.extend([Path(__file__), HERE / "paper_timing_metrics.py", HERE / "paper_ml_transport.py"])
    return {f.name: digest(f) for f in files}


def validate(blocks, data, out):
    transport_check(blocks).to_csv(out / "transport.csv", index=False)
    scores = score("validation", blocks, data, out)
    eligible = scores.query("model in @MODELS and objective == 'fee' and mode == 'rolling'")
    winner = eligible.sort_values(["over_optimum_pct", "model"]).iloc[0]
    write_json(
        out / "selection.json",
        {
            "model": winner.model,
            "objective": "fee",
            "mode": "rolling",
            "validation_over_optimum_pct": winner.over_optimum_pct,
            "fingerprints": frozen_files(out),
        },
    )
    print("Selezione su validation:", winner.model, winner.over_optimum_pct, flush=True)


def test_locked(blocks, data, out):
    selection = json.loads((out / "selection.json").read_text())
    if selection["fingerprints"] != frozen_files(out):
        raise ValueError("Fit, codice o validation cambiati dopo la scelta del candidato")
    score("testing", blocks, data, out)
    from .paper_ml_regimes import write_regimes

    write_regimes(blocks, out)
    for name in ("scores", "forecast", "paired", "daily"):
        frames = [pd.read_csv(out / f"{name}_{r}.csv") for r in ("validation", "testing")]
        pd.concat(frames, ignore_index=True).to_csv(out / f"{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "train", "validate", "test"), default="all")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = load_paper_blocks(ROOT)
    with tempfile.TemporaryDirectory(prefix="kairos-ml-") as work:
        for name, function in (("train", train), ("validate", validate), ("test", test_locked)):
            if args.stage in ("all", name):
                function(blocks, Path(work), OUT)


if __name__ == "__main__":
    main()
