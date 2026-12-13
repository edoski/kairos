"""Chronological ablations, validation-only fitting and immutable refinement selection."""

import argparse
import json
import pickle
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch

from ..paper_ml_paths import fee_paths
from ..paper_timing_cohort import DATASET_SHA256, PAPER_WINDOWS, paper_origins
from ..paper_timing_ml import digest
from ..stopping_metrics import _draw_counts
from .capacity import OUTPUT, ROOT, peak_rss_bytes
from .capacity_validation import scores
from .research_data import RESULTS, cached_features, development_blocks
from .research_kernel import fit_model, forecast_model, replay_model, support_summary
from .research_prefix import internal_rows
from .research_price import fit_price, replay_price
from .study import LOCK, verify_lock

SOURCE = Path(__file__).parent
REFERENCE = "frozen_refit"


def read(name):
    return json.loads((RESULTS / name).read_text())


def store_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda n: n.item()) + "\n")
    tmp.replace(path)


def fit(blocks, rows, x, spec):
    return fit_price(blocks, rows, x) if "refresh" in spec else fit_model(blocks, rows, x, spec)


def replay(blocks, rows, x, model, spec):
    if "refresh" in spec:
        return replay_price(blocks, rows, x, model, spec["refresh"])
    return replay_model(blocks, rows, x, model)


def support(model):
    if "kernels" in model:
        return support_summary(model)
    result = []
    for band, (p, counts) in enumerate(zip(model["prob"], model["counts"], strict=True)):
        np.testing.assert_allclose(p.sum(axis=(1, 2)), 1, atol=1e-14)
        result.append(
            dict(
                price_group=band,
                n_train=counts.sum(),
                states=len(counts),
                min_count=counts.min(),
                median_count=np.median(counts),
                max_count=counts.max(),
                min_effective=counts.min(),
                occupied_joint=np.count_nonzero(p),
                joint_cells=p.size,
            )
        )
    return pd.DataFrame(result)


def run_one(blocks, name, conf, role, encoder="original"):
    path = RESULTS / role / f"{name}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    spec = conf["spec"]
    if role == "internal":
        train, rows = internal_rows(blocks)
        tx, vx = [
            np.load(RESULTS / f"prefix_{part}.npy", mmap_mode="r") for part in ("train", "hold")
        ]
    else:
        train, rows = [paper_origins(blocks, r) for r in ("training", "validation")]
        tx, vx = [cached_features(blocks, r, encoder) for r in ("training", "validation")]
    fingerprints = {
        "corpus": DATASET_SHA256,
        "training_states": digest(Path(tx.filename)),
        "replay_states": digest(Path(vx.filename)),
        "kernel_source": digest(SOURCE / "research_kernel.py"),
        "price_source": digest(SOURCE / "research_price.py"),
    }
    saved = json.loads(path.read_text()) if path.exists() else None
    if saved is not None:
        if saved["spec"] != spec or saved["encoder"] != encoder:
            raise ValueError(f"Different configuration for {path}")
        if "inputs" in saved:
            if (
                saved["inputs"] != fingerprints
                or digest(path.with_suffix(".npy")) != saved["offsets_sha256"]
            ):
                raise ValueError(f"Input or decision change detected for {path}")
            return saved
    start = time.monotonic()
    model = fit(blocks, train, tx, spec)
    built = time.monotonic()
    evidence = replay(blocks, rows, vx, model, spec)
    solved = time.monotonic()
    sup = support(model)
    sup.to_csv(path.with_suffix(".csv"), index=False)
    heights = blocks.block_number.to_numpy()[rows]
    np.testing.assert_array_equal(evidence.parent_height, heights)
    fees = fee_paths(blocks, rows)
    costs = fees[np.arange(len(rows)), evidence.offset.to_numpy() - 1]
    result = dict(
        name=name,
        family=conf["family"],
        inputs=fingerprints,
        spec=spec,
        role=role,
        encoder=encoder,
        **scores(fees, evidence),
        sum_selected_wei=int(costs.sum()),
        first_half_wei=costs[: len(rows) // 2].mean(),
        second_half_wei=costs[len(rows) // 2 :].mean(),
        min_train_count=sup.min_count.min(),
        min_effective=sup.min_effective.min(),
        occupied_frac=sup.occupied_joint.sum() / sup.joint_cells.sum(),
        fallbacks=int(evidence.integer_fallbacks.sum()),
        fit_seconds=built - start,
        replay_seconds=solved - built,
        peak_rss_bytes=peak_rss_bytes(),
    )
    if name == REFERENCE and role == "validation":
        archived = pd.read_parquet(OUTPUT / "combination_64_price_validation.parquet")
        np.testing.assert_array_equal(evidence.offset, archived.offset)
        np.testing.assert_array_equal(evidence.parent_height, archived.parent_height)
        np.testing.assert_allclose(evidence.expected_wei, archived.expected_wei, atol=2e-6, rtol=0)
    # Offsets retain each paired comparison without storing every candidate kernel.
    if saved is not None:
        np.testing.assert_array_equal(evidence.offset, np.load(path.with_suffix(".npy")))
        assert saved["sum_selected_wei"] == result["sum_selected_wei"]
    np.save(path.with_suffix(".npy"), evidence.offset.to_numpy())
    result["offsets_sha256"] = digest(path.with_suffix(".npy"))
    store_json(path, result)
    print(role, name, round(result["cost_wei"]), flush=True)
    return result


def first_stage():
    return {
        **read("preregistration.json")["first_stage"],
        **read("preregistration_details.json")["extra"],
    }


def run_kernels(blocks):
    roster = first_stage()
    by_role = {
        role: {name: run_one(blocks, name, cfg, role) for name, cfg in roster.items()}
        for role in ("validation", "internal")
    }
    accepted, sequence = REFERENCE, []
    for family in ("state", "price", "header", "smoothing"):
        rows = by_role["validation"]
        best = min(
            (n for n in roster if roster[n]["family"] == family),
            key=lambda n: (rows[n]["sum_selected_wei"], n),
        )
        if any(
            by_role[r][best]["sum_selected_wei"] >= by_role[r][REFERENCE]["sum_selected_wei"]
            for r in by_role
        ):
            continue
        if accepted == REFERENCE:
            accepted = best
            sequence.append(best)
            continue
        name = f"{accepted}__{best}"
        cfg = {"spec": {**rows[accepted]["spec"], **rows[best]["spec"]}, "family": "combination"}
        for r in by_role:
            by_role[r][name] = run_one(blocks, name, cfg, r)
        if all(
            by_role[r][name]["sum_selected_wei"] < by_role[r][accepted]["sum_selected_wei"]
            for r in by_role
        ):
            accepted = name
        sequence.append(name)
    winner = min(
        by_role["validation"], key=lambda n: (by_role["validation"][n]["sum_selected_wei"], n)
    )
    store_json(
        RESULTS / "kernel_stage.json",
        dict(
            winner=winner,
            spec=by_role["validation"][winner]["spec"],
            sequence=sequence,
            completed_utc=datetime.now(UTC).isoformat(),
        ),
    )


def rank(blocks):
    rows = paper_origins(blocks, "validation")
    fees = fee_paths(blocks, rows)
    days = blocks.timestamp.to_numpy()[rows] // 86400
    _, groups, counts = np.unique(days, return_inverse=True, return_counts=True)
    draws = _draw_counts(len(counts), 1, 5000, 2026)
    idx = np.arange(len(rows))
    old = pd.read_parquet(OUTPUT / "combination_64_price_validation.parquet")
    ref = fees[idx, old.offset.to_numpy() - 1]
    result = []
    first = first_stage()
    kernel = read("kernel_stage.json")
    eligible = set(first) | set(kernel["sequence"])
    eligible.update(
        kernel["winner"] + "__" + enc for enc in read("preregistration_details.json")["learning"]
    )
    for name in sorted(eligible):
        path = RESULTS / "validation" / (name + ".json")
        row = json.loads(path.read_text())
        costs = fees[idx, np.load(path.with_suffix(".npy")) - 1]
        assert int(costs.sum()) == row["sum_selected_wei"]
        delta = costs - ref
        sums = np.bincount(groups, weights=delta)
        lower, upper = np.quantile((draws @ sums) / (draws @ counts), [0.025, 0.975])
        row.update(
            delta_frozen=delta.mean(),
            lower=lower,
            upper=upper,
            changed=int(np.count_nonzero(np.load(path.with_suffix(".npy")) != old.offset)),
        )
        inside = RESULTS / "internal" / path.name
        if inside.exists():
            internal = json.loads(inside.read_text())
            base = read("internal/frozen_refit.json")
            for key in ("cost_wei", "first_half_wei", "second_half_wei"):
                row["internal_delta_" + key] = internal[key] - base[key]
        result.append(row)
    result = pd.DataFrame(result).sort_values(["sum_selected_wei", "name"])
    result.to_csv(RESULTS / "validation_ranking.csv", index=False)
    return result


def freeze(blocks):
    verify_lock()
    if (RESULTS / "selection.json").exists():
        raise FileExistsError("Use the existing lock for replay")
    kernel = read("kernel_stage.json")
    for enc in read("preregistration_details.json")["learning"]:
        run_one(
            blocks,
            kernel["winner"] + "__" + enc,
            {"family": "learning", "spec": kernel["spec"]},
            "validation",
            enc,
        )
    table = rank(blocks)
    winner = table[table.name != REFERENCE].iloc[0].to_dict()
    spec, name, enc = winner["spec"], winner["name"], winner["encoder"]
    train, val = [paper_origins(blocks, r) for r in ("training", "validation")]
    tx, vx = [cached_features(blocks, r, enc) for r in ("training", "validation")]
    model = fit(blocks, train, tx, spec)
    frame = replay(blocks, val, vx, model, spec)
    np.testing.assert_array_equal(frame.offset, np.load(RESULTS / "validation" / (name + ".npy")))
    frame.to_parquet(RESULTS / "winner_validation.parquet", index=False)
    if "kernels" in model:
        fc, dep = forecast_model(blocks, val, vx, model)
        fc.to_csv(RESULTS / "kernel_forecast_validation.csv", index=False)
        dep.to_csv(RESULTS / "kernel_dependence_validation.csv", index=False)
    target = RESULTS / "winner.pkl"
    with target.with_suffix(".tmp").open("wb") as stream:
        pickle.dump(model, stream, protocol=5)
    target.with_suffix(".tmp").replace(target)
    files = {
        LOCK,
        ROOT / "uv.lock",
        *(
            SOURCE / f"research_{part}.py"
            for part in (
                "audit",
                "data",
                "forecasts",
                "kernel",
                "prefix",
                "price",
                "replay",
                "study",
            )
        ),
        *RESULTS.glob("*.json"),
        RESULTS / "winner.pkl",
        RESULTS / "winner_validation.parquet",
        RESULTS / "validation_ranking.csv",
        *RESULTS.glob("validation/*"),
        *RESULTS.glob("internal/*"),
        *RESULTS.glob("features_*.npy"),
        *RESULTS.glob("prefix*.*"),
        RESULTS / "encoder_forecasts_validation.csv",
        *RESULTS.glob("kernel_diagnostics/*"),
        *RESULTS.glob("audit/*.csv"),
        *RESULTS.glob("audit/*.json"),
        *(ROOT / f"tests/test_research_{part}.py" for part in ("data", "kernel", "price")),
    }
    # Existing freeze authenticates the released encoders and their original training artifacts.
    extra = {ROOT / f for f in verify_lock()["sha256"]}
    for p in (
        SOURCE.parent / "paper_ml_features.py",
        SOURCE.parent / "paper_ml_prototypes.py",
        SOURCE.parent / "paper_timing_metrics.py",
        SOURCE.parent / "paper_ml_paths.py",
    ):
        extra.add(p)
    record = dict(
        freeze_utc=datetime.now(UTC).isoformat(),
        winner=name,
        encoder=enc,
        spec=spec,
        metric=read("preregistration.json")["primary"],
        defaults=read("preregistration.json")["defaults"],
        ranked_roster=table.name.tolist(),
        runtime=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            prefix_sklearn=read("prefix.json")["sklearn"],
            pandas=pd.__version__,
            torch=torch.__version__,
            inference_device="cpu",
        ),
        bootstrap=dict(seed=2026, replications=5000, spans_days=[1, 3]),
        independent_primary="new minus KAIROS, upper day-bootstrap 95% limit < 0",
        validation_total_wei=winner["sum_selected_wei"],
        validation_cost_wei=winner["cost_wei"],
        baseline="combination_64_price",
        previous_lock_sha256=digest(LOCK),
        dataset_sha256=DATASET_SHA256,
        windows=PAPER_WINDOWS,
        policy=read("preregistration.json")["policy"],
        confirmation=read("preregistration.json")["confirmation"],
        sha256={str(p.relative_to(ROOT)): digest(p) for p in sorted(files | extra)},
    )
    with (RESULTS / "selection.json").open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


def verified():
    lock = read("selection.json")
    for name, sha in lock["sha256"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Refinement freeze mismatch: {name}")
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("kernels", "freeze"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if (RESULTS / "selection.json").exists():
        raise FileExistsError("This refinement already has a frozen candidate")
    blocks = development_blocks()
    if args.stage == "kernels":
        run_kernels(blocks)
    else:
        freeze(blocks)


if __name__ == "__main__":
    main()
