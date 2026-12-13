"""Rebuild the July comparison from frozen actions into an empty, isolated output tree."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

from ..e2e_validation import survival
from ..end_to_end import execution, study
from . import evaluate, evaluate_bounds, metrics

BASE = Path("outputs/control_exp")
OUT = BASE / "laurent_benchmark"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dependencies():
    old = study.OUT
    paths = [
        old / "cohort/episodes.parquet",
        old / "cohort/blocks.parquet",
        old / "rolling_actions.parquet",
        old / "rolling/cap_sensitivity.parquet",
        study.PILOT / "phase7_5/configuration.json",
        execution.OUT / "configuration.json",
        execution.OUT / "hazard_surface.parquet",
        survival.OUT / "selection.json",
        survival.OUT / "surface.parquet",
    ]
    for day in ("2026-07-19", "2026-07-20", "2026-07-21"):
        paths.append(old / f"laurent/actions_{day}.parquet")
    for role in ("validation", "test"):
        paths.append(OUT / f"calibrated/actions_{role}.parquet")
        for family in ("ar", "sequential"):
            for sigma in (3, 4, 5):
                p = old / f"bellman/{role}_{family}_priority_log_{sigma}.parquet"
                paths.extend([p, p.with_suffix(".json")])
            paths.append(old / f"bellman/{role}_{family}_conditional_log_4.parquet")
    return paths


def dependency_smoke(repo, work):
    driver = repo / "experiments/math_exp/control_exp/laurent_benchmark/reproduce.sh"
    qa = repo / OUT / "qa"
    qa.mkdir(exist_ok=True, parents=True)
    records = []
    for mode, expected in (
        ("no_venv", "Missing project Python:"),
        ("no_archives", "Missing frozen inputs:"),
    ):
        if mode == "no_archives":
            for folder in (".venv", "experiments", "src"):
                (work / folder).symlink_to(repo / folder)
        proc = subprocess.run(
            ["sh", str(driver), "--preflight"], cwd=work, text=True, capture_output=True
        )
        if proc.returncode == 0 or expected not in proc.stderr:
            raise RuntimeError(
                f"{mode}: unexpected preflight status {proc.returncode}: {proc.stderr}"
            )
        records.append(f"{mode}: expected failure ({proc.returncode})\n{proc.stderr}")
    (qa / "dependency_smoke.log").write_text("\n".join(records))
    with (qa / "preflight.log").open("w") as log:
        subprocess.run(
            ["sh", str(driver), "--preflight"],
            cwd=repo,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def run():
    repo = Path.cwd()
    start = perf_counter()
    results = {}
    with tempfile.TemporaryDirectory(prefix="kairos-lbf-score-") as directory:
        work = Path(directory)
        dependency_smoke(repo, work)
        for rel in dependencies():
            (work / rel).parent.mkdir(parents=True, exist_ok=True)
            (work / rel).symlink_to(repo / rel)
        # Expose only the July projection used by the frozen evaluator.
        july = execution.market(repo).reset_index()
        p = work / "outputs/zenodo-22094893/datasets" / execution.CORPUS / "blocks.parquet"
        p.parent.mkdir(parents=True)
        july.to_parquet(p, index=False)
        bits = [
            ("pilot", True),
            ("validation", False),
            ("validation", True),
            ("test", False),
            ("test", True),
        ]
        os.chdir(work)
        try:
            for role, combined in bits:
                evaluate.run(role, combined)
                if role == "validation":
                    metrics.run("freeze" if combined else "freeze-raw")
                if role == "validation" and not combined:
                    continue
                metrics.run(role if combined else "test-raw")
                if role != "pilot" and combined:
                    evaluate_bounds.run(role, True)
            compared = [
                *sorted((OUT / "metrics").rglob("*")),
                *sorted((OUT / "evaluation").iterdir()),
            ]
            for candidate in compared:
                if not candidate.is_file():
                    continue
                original = repo / candidate
                if candidate.name == "run.json" or candidate in (
                    OUT / "evaluation" / f"{role}.json" for role in ("pilot", "validation", "test")
                ):
                    expected = json.loads(original.read_text())
                    actual = json.loads(candidate.read_text())
                    for key in ("seconds", "time_seconds"):
                        actual.pop(key, None)
                        expected.pop(key, None)
                    if actual != expected:
                        raise ValueError(f"{candidate}: non-timing provenance changed")
                    mode = "identical non-timing fields"
                else:
                    if digest(candidate) != digest(original):
                        raise ValueError(f"{candidate}: file differs from independent rebuild")
                    mode = "identical bytes"
                results[str(candidate.relative_to(OUT))] = dict(
                    comparison=mode, original_sha256=digest(original)
                )
        finally:
            os.chdir(repo)
    receipt = dict(
        verified=True,
        input_files=[str(x) for x in dependencies()],
        july_headers=len(july),
        stages=bits,
        products=results,
        seconds=perf_counter() - start,
    )
    final = OUT / "qa/cold_economic_rebuild.json"
    final.parent.mkdir(exist_ok=True, parents=True)
    tmp = final.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    tmp.replace(final)
    print(f"{len(results)} release artifacts reproduced in an isolated output directory")


if __name__ == "__main__":
    run()
