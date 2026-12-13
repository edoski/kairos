"""Cold rerun of the archived chance-constrained policy on the fixed July cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..end_to_end import laurent

BASE = Path("outputs/control_exp")
OLD = BASE / "end_to_end"
DAYS = ("2026-07-19", "2026-07-20", "2026-07-21")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture_thresholds(day, output):
    """Emit the existing solver's full donor sample while running its unmodified policy."""
    solve = laurent.thresholds
    block = pd.read_parquet(
        OLD / "cohort/blocks.parquet", columns=["parent_height"], filters=[("day", "==", day)]
    ).parent_height.min()

    def capture(tx, chain, origins):
        matrix = solve(tx, chain, origins)
        target = output / f"thresholds_{day}.npz"
        with target.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream, origin=block + origins, thresholds=matrix)
        target.with_suffix(".tmp").replace(target)
        return matrix

    laurent.thresholds = capture
    try:
        laurent.run_day(day)
    finally:
        laurent.thresholds = solve


def rerun():
    """Only these three raw ZIPs and the two cohort tables enter the new run."""
    root = Path.cwd()
    original = root / OLD
    saved = root / BASE / "laurent_benchmark/forecast"
    saved.mkdir(parents=True, exist_ok=True)
    spec = Path(laurent.__file__).with_name("laurent_freeze.json")
    assert spec.read_bytes() == (original / "laurent/freeze.json").read_bytes()
    receipt = {
        "spec_sha256": sha(spec),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "compiler": subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
        "inputs": {},
        "stages": {},
        "products": {},
    }
    source_dir = spec.parent
    review = json.loads((source_dir / "laurent_source_review.json").read_text())
    assert review["freeze_sha256"] == sha(spec)
    assert review["original_sources"] == json.loads(spec.read_text())["sources"]
    for name, digest in review["reviewed_sources"].items():
        assert sha(source_dir / name) == digest
    receipt["policy_sources"] = review["reviewed_sources"]

    def persist(source):
        destination = saved / source.name
        temporary = destination.with_suffix(".tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(destination)

    def save_receipt():
        path = saved / "forecast_replay.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt, indent=2) + "\n")
        tmp.replace(path)

    with tempfile.TemporaryDirectory(prefix="kairos-lbf-replay-") as tmp:
        work = Path(tmp)
        trial = work / OLD
        (trial / "cohort").mkdir(parents=True)
        for name in ("blocks.parquet", "episodes.parquet"):
            (trial / "cohort" / name).symlink_to(original / "cohort" / name)
            receipt["inputs"][str(OLD / "cohort" / name)] = sha(original / "cohort" / name)
        for day in DAYS:
            location = "mempool_pilot" if day == DAYS[0] else "phase7_6/days"
            path = BASE / location / day / f"{day}.csv.zip"
            (work / path).parent.mkdir(parents=True, exist_ok=True)
            (work / path).symlink_to(root / path)
        env = os.environ | {
            "PYTHONPATH": os.pathsep.join([str(root), str(root / "src")]),
            "MPLCONFIGDIR": str(work / "mpl"),
            "MPLBACKEND": "Agg",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        }

        def stage(label, module, *args):
            package = "experiments.math_exp.control_exp."
            if module == "capture":
                cmd = [
                    sys.executable,
                    "-m",
                    package + "laurent_benchmark.forecast_replay",
                    "--capture",
                    str(saved),
                ]
            else:
                cmd = [sys.executable, "-m", package + "end_to_end." + module]
            before = time.monotonic()
            subprocess.run([*cmd, *args], cwd=work, env=env, check=True)
            receipt["stages"][label] = {"seconds": time.monotonic() - before}
            save_receipt()

        def compare(rel):
            current, earlier = trial / rel, original / rel
            if rel.endswith(".parquet"):
                df = pd.read_parquet(current)
                pd.testing.assert_frame_equal(df, pd.read_parquet(earlier), check_exact=True)
                count = len(df)
            else:
                count = None
                if current.read_bytes() != earlier.read_bytes():
                    raise ValueError(f"{rel}: different bytes from the archived result")
            receipt["products"][rel] = {
                "rows": count,
                "sha256": sha(current),
                "same_bytes": sha(current) == sha(earlier),
            }
            persist(current)

        stage("historical synthetic", "laurent_historical")
        compare("laurent/historical_synthetic.json")
        for day, pilot in [(DAYS[0], True), *[(d, False) for d in DAYS]]:
            label = "pilot" if pilot else day
            if day == DAYS[1]:
                (trial / "laurent/freeze.json").write_bytes(spec.read_bytes())
            stage(label, "laurent" if pilot else "capture", day, *(["--pilot"] if pilot else []))
            if not pilot:
                matrix = saved / f"thresholds_{day}.npz"
                with np.load(matrix) as sample:
                    assert sample["thresholds"].shape == (len(sample["origin"]), laurent.DONORS)
                receipt["products"][matrix.name] = {"sha256": sha(matrix)}
            for product, ext in (
                ("actions", "parquet"),
                ("calibration", "parquet"),
                ("convergence", "csv"),
            ):
                compare(f"laurent/{product}_{label}.{ext}")
            name = f"run_{label}.json"
            new = json.loads((trial / "laurent" / name).read_text())
            old = json.loads((original / "laurent" / name).read_text())
            assert {k: v for k, v in new.items() if k != "seconds"} == {
                k: v for k, v in old.items() if k != "seconds"
            }
            receipt["inputs"][day + ".csv.zip"] = new["sha256_raw"]
            persist(trial / "laurent" / name)
            receipt["stages"][label]["origins"] = new["origins"]
            receipt["stages"][label]["transactions"] = new["transactions"]
            save_receipt()
        stage("validation capacity sensitivity", "laurent_audit", "--sensitivity")
        compare("laurent/validation_capacity_sensitivity.parquet")
        compare("laurent/validation_queue_audit.csv")
        stage("aggregation and observed calibration", "laurent_audit")
        for name in (
            "quoted.csv",
            "observed_calibration.csv",
            "observed_at_quote.csv",
            "matched_bootstrap.csv",
            "convergence_summary.csv",
            "freeze.json",
        ):
            compare("laurent/" + name)
        compare("laurent_actions.parquet")
        # Rendering may depend on local font caches. Only numeric data enter the decisions.
        plot = "laurent/observed_at_quote.png"
        receipt["products"][plot] = {
            "sha256": sha(trial / plot),
            "same_bytes": sha(trial / plot) == sha(original / plot),
        }
        persist(trial / plot)
    receipt["complete"] = True
    save_receipt()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("day", nargs="?", choices=DAYS)
    args = parser.parse_args()
    if bool(args.capture) != bool(args.day):
        parser.error("--capture requires an output directory and a day")
    if args.capture:
        capture_thresholds(args.day, args.capture)
    else:
        rerun()
