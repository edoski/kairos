"""Preregister, fit, freeze, then replay continuation regressions on matched origins."""

import argparse
import fcntl
import hashlib
import json
import os
import pickle
import platform
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..paper_timing_cohort import DATASET_SHA256, PAPER_WINDOWS

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[3]
OUT = ROOT / "outputs/control_exp/continuation_bellman"
PROTOCOL = ROOT / "docs/math_dev/protocollo_regressione_continuazione.md"
FOLDS = (0, 0.025, 0.05, 0.10, 0.20, 0.40, 0.65, 0.82, 1)
COUNTS = {r: b - a + 1 for r, (a, b) in PAPER_WINDOWS.items()}


def roster():
    configs = []

    def add(model, estimator="fvi", target="ratio", state="enriched", weight="uniform", oof=True):
        name = "_".join(
            [model, estimator, target, state]
            + ([] if weight == "uniform" else [weight])
            + ([] if oof else ["simple"])
        )
        configs.append(
            dict(
                name=name,
                model=model,
                estimator=estimator,
                target=target,
                state=state,
                weight=weight,
                crossfit=oof,
                eligible=oof,
            )
        )

    for state in ("minimal", "signals", "history", "enriched", "prototype"):
        add("ridge", state=state)
    for target in ("absolute", "gap"):
        add("ridge", target=target)
    for weight in ("price", "price2"):
        add("ridge", weight=weight)
    add("ridge", "lsmc")
    for estimator in ("fvi", "lsmc"):
        add("ridge", estimator, oof=False)
        add("boost", estimator)
        add("boost", estimator, state="prototype")
        add("mlp", estimator)
    add("boost", state="signals")
    add("mlp_aux")
    assert len(configs) == 20 and len({c["name"] for c in configs}) == 20
    return configs


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        json.dump(record, file, indent=2, allow_nan=False)
        file.write("\n")
    os.replace(file.name, path)


def now():
    return datetime.now(UTC).isoformat()


def read(name):
    return json.loads((OUT / name).read_text())


def register():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "preregistration.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    record = dict(
        registered_utc=now(),
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        windows=PAPER_WINDOWS,
        origins=COUNTS,
        dataset_sha256=DATASET_SHA256,
        seed=2026,
        folds=FOLDS,
        purge=25,
        internal_folds=[0.4, 0.65, 0.82],
        roster=roster(),
        criterion=(
            "minimum integer sum of chosen validation fees among eligible candidates, "
            "exact tie by lexicographic ID"
        ),
        head_budget={
            "ridge": {"normalized_penalty": 0.0001},
            "boost": {
                "iterations": 48,
                "max_leaf_nodes": 15,
                "learning_rate": 0.10,
                "bins": 63,
                "min_leaf": 100,
            },
            "mlp": {
                "hidden": [64, 32],
                "epochs": 12,
                "batch": 4096,
                "adamw_lr": 0.001,
                "weight_decay": 0.0001,
            },
            "mlp_aux": {"shared_trunk": "same as mlp", "auxiliary_q2_loss": 0.25},
        },
        signal_budget=(
            "See signed protocol; every eligible origin used, chronological burn-ins per horizon."
        ),
        policy=(
            "5 opportunities; include surely at chosen block, zero priority, "
            "send on tie, mandatory fifth"
        ),
        prospective={
            "period_utc": "2027-01-01/2027-02-15 exclusive",
            "family": 4,
            "two_sided_simultaneous_percent": 98.75,
        },
        bootstrap={"draws": 5000, "seed": 2026, "utc_day_spans": [1, 3]},
        protocol_sha256=sha(PROTOCOL),
    )
    atomic_json(manifest, record)
    print("Registered", len(record["roster"]), "configurations", sha(manifest), flush=True)


def settings():
    manifest = read("preregistration.json")
    if manifest["protocol_sha256"] != sha(PROTOCOL) or manifest["roster"] != roster():
        raise ValueError("Preregistered roster or protocol changed")
    return manifest


def development_only():
    if (OUT / "freeze.json").exists():
        raise FileExistsError("Development of this frozen study is closed")


def economic_score(b, origins, offsets):
    if (
        offsets.shape != origins.shape
        or offsets.dtype.kind not in "ui"
        or not np.all((offsets >= 1) & (offsets <= 5))
    ):
        raise ValueError("Expected an offset in 1..5 for every origin")
    selected = b[origins + offsets.astype(np.int64) - 1]
    if int(selected.max()) * len(selected) > np.iinfo(np.int64).max:
        raise OverflowError("Exact candidate cost sum exceeds int64")
    total = int(selected.sum(dtype=np.int64))
    return {
        "n": len(selected),
        "sum_wei": total,
        "mean_wei": total / len(selected),
        "delta_send_wei": float((selected - b[origins]).mean()),
    }


def fit_one(config):
    dest = OUT / "development" / config["name"]
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _fit_one(config, dest)


def _fit_one(config, dest):
    import torch

    from . import backward, data, models

    development_only()
    name = config["name"]
    if (dest / "result.json").exists():
        result = json.loads((dest / "result.json").read_text())
        if result["model_sha256"] != sha(dest / "policy.pkl"):
            raise ValueError(f"Checkpoint mismatch for {name}")
        return
    started = time.monotonic()
    x, b, _, _ = data.load_role("training", config["state"])
    origins = np.arange(len(b) - 4)
    assert len(origins) == COUNTS["training"]
    segments = []
    print(now(), "start", name, flush=True)

    def score_segment(policy, rows):
        if rows[0] < int(0.4 * len(origins)):
            return
        offset = backward.replay(policy, x, b, rows)
        segments.append(
            dict(start=int(rows[0]), end=int(rows[-1]), **economic_score(b, rows, offset))
        )

    policy = backward.fit_policy(
        x,
        b,
        origins,
        models.make_head(config["model"], seed=2026),
        estimator=config["estimator"],
        target=config["target"],
        weight=config["weight"],
        crossfit=config["crossfit"],
        purge=25,
        folds=FOLDS,
        callback=score_segment,
    )
    assert len(segments) == 3
    del x, b
    x, b, _, _ = data.load_role("validation", config["state"])
    rows = np.arange(len(b) - 4)
    assert len(rows) == COUNTS["validation"]
    offsets = backward.replay(policy, x, b, rows)
    q = backward.q_path(policy, x, b, rows)
    paths = np.lib.stride_tricks.sliding_window_view(b, 5)
    diagnostics = []
    later = paths[:, -1].copy()
    for j in range(3, -1, -1):
        error = q[:, j] - later
        diagnostics.append(
            dict(
                k=5 - j,
                bias_wei=float(error.mean()),
                rmse_wei=float(np.sqrt((error**2).mean())),
                v_root_wei=float(np.minimum(paths[:, j], q[:, j]).mean()),
            )
        )
        later = np.where(backward.stop_now(paths[:, j], q[:, j]), paths[:, j], later)
    np.testing.assert_array_equal(later, paths[rows, offsets - 1])
    with (dest / "policy.tmp").open("wb") as file:
        pickle.dump(policy, file, protocol=5)
    os.replace(dest / "policy.tmp", dest / "policy.pkl")
    np.save(dest / "offset_validation.npy", offsets, allow_pickle=False)
    audit = policy.audit
    if hasattr(audit, "to_dict"):
        audit = audit.to_dict("records")
    result = dict(
        config=config,
        validation=economic_score(b, rows, offsets),
        internal=segments,
        diagnostics_validation=diagnostics,
        audit=audit,
        model_sha256=sha(dest / "policy.pkl"),
        seconds=time.monotonic() - started,
        end_utc=now(),
        torch_threads=torch.get_num_threads(),
    )
    atomic_json(dest / "result.json", result)
    print(now(), "complete", name, round(result["seconds"], 1), "s", flush=True)


def freeze():
    import scipy
    import torch

    from . import data

    development_only()
    spec = settings()
    candidates = [read(f"development/{item['name']}/result.json") for item in spec["roster"]]
    _, b, _, _ = data.load_role("validation", "minimal")
    for item, planned in zip(candidates, spec["roster"], strict=True):
        if item["config"] != planned:
            raise ValueError("Candidate settings differ from preregistration")
        path = OUT / "development" / item["config"]["name"]
        if sha(path / "policy.pkl") != item["model_sha256"]:
            raise ValueError("Candidate weights changed")
        offsets = np.load(path / "offset_validation.npy")
        assert economic_score(b, np.arange(len(b) - 4), offsets) == item["validation"]
    best = min(
        (c for c in candidates if c["config"]["eligible"]),
        key=lambda c: (c["validation"]["sum_wei"], c["config"]["name"]),
    )
    ranking = [
        {
            **c["config"],
            **c["validation"],
            "seconds": c["seconds"],
            **{
                f"internal_{i + 1}_delta_send_wei": s["delta_send_wei"]
                for i, s in enumerate(c["internal"])
            },
        }
        for c in candidates
    ]
    pd.DataFrame(ranking).sort_values(["sum_wei", "name"]).to_csv(OUT / "ranking.csv", index=False)
    name = best["config"]["name"]
    from . import backward

    winner_dir = OUT / "development" / name
    with (winner_dir / "policy.pkl").open("rb") as stream:
        policy = pickle.load(stream)
    x, b, _, _ = data.load_role("validation", best["config"]["state"])
    validation_rows = np.arange(len(b) - 4)
    q = backward.q_path(policy, x, b, validation_rows)
    offsets = backward.replay(policy, x, b, validation_rows)
    np.testing.assert_array_equal(offsets, np.load(winner_dir / "offset_validation.npy"))
    np.save(winner_dir / "q_validation.npy", q, allow_pickle=False)
    files = set(SOURCE.glob("*.py")) | {PROTOCOL, OUT / "preregistration.json", OUT / "ranking.csv"}
    files.update(p for p in (OUT / "development").glob("*/*") if p.suffix != ".lock")
    files.update(p for p in (OUT / "data").rglob("*") if p.is_file() and p.suffix != ".lock")
    previous = [
        OUT.parent / p / "selection.json"
        for p in ["distributional_bellman", "distributional_refinement"]
    ]
    for path in previous:
        files.add(path)
        for fname, expected in json.loads(path.read_text())["sha256"].items():
            f = ROOT / fname
            files.add(f)
            if sha(f) != expected:
                raise ValueError(f"Old freeze mismatch: {fname}")
    files.update(
        (SOURCE.parent / name)
        for name in [
            "paper_ml_features.py",
            "paper_ml_prototypes.py",
            "paper_timing_policy.py",
            "paper_timing_cohort.py",
            "mempool_audit.py",
        ]
    )
    files.add(ROOT / "src/kairos/temporal.py")
    from . import inference, prospective

    for filename, produce in [
        ("validation_features_check.json", inference.audit_validation),
        ("prospective_validation_checks.json", prospective.audit_validation),
    ]:
        evidence = OUT / filename
        if not evidence.is_file():
            atomic_json(evidence, produce())
        files.add(evidence)
    files.update((ROOT / "tests").glob("test_continuation*.py"))
    files.update(p for p in (OUT / "numerics").iterdir() if p.suffix in {".json", ".csv"})
    from ..inclusion_boosting import _external_python

    worker = _external_python()
    worker_runtime = subprocess.check_output(
        [worker, "-c", "import sys, sklearn; print(sys.version.split()[0],sklearn.__version__)"],
        text=True,
    ).split()

    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    atomic_json(
        OUT / "freeze.json",
        dict(
            frozen_utc=now(),
            winner=name,
            config=best["config"],
            policy_file=f"development/{name}/policy.pkl",
            validation=best["validation"],
            prior_manifests=[str(p.relative_to(ROOT)) for p in previous],
            runtime={
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "torch": torch.__version__,
                "scipy": scipy.__version__,
                "platform": platform.platform(),
                "mps": torch.backends.mps.is_available(),
                "sklearn_worker": worker_runtime,
                "cpu_count": os.cpu_count(),
            },
            sha256={str(path.relative_to(ROOT)): sha(path) for path in sorted(files)},
        ),
    )
    print("Frozen", name, sha(OUT / "freeze.json"), flush=True)


def verify():
    lock = read("freeze.json")
    for name, value in lock["sha256"].items():
        if sha(ROOT / name) != value:
            raise ValueError(f"Freeze mismatch: {name}")
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["register", "train", "freeze", "verify", "evaluate"])
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    if args.stage == "register":
        register()
    elif args.stage == "train":
        import torch

        torch.set_num_threads(int(os.environ.get("KAIROS_TORCH_THREADS", "2")))
        configs = settings()["roster"]
        if args.names and set(args.names) - {c["name"] for c in configs}:
            raise ValueError("Unknown candidate")
        for c in configs:
            if not args.names or c["name"] in args.names:
                fit_one(c)
    elif args.stage == "freeze":
        freeze()
    elif args.stage == "evaluate":
        from .replay import evaluate_frozen

        evaluate_frozen()
    else:
        print(verify()["winner"])


if __name__ == "__main__":
    main()
