"""Reconcile local checkpoints only. No fitting, simulation, RPC or timing run."""

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ..version_validation.manifest import DATA, DOC, MANIFEST, checksums, sha
from . import admission, economics, factual

HERE = Path("experiments/math_exp/control_exp/execution_audit")
OUT = DATA / "execution_audit"
PILOT = DATA / "full_control/pilot/origins.parquet"
ACTIONS = DATA / "version_validation/support/pilot/actions.parquet"
JULY = "3aadc9213f65d143fefc94558d4c1169c36a2ff5e1e6e1eb3217c311ed73d886"


def timing_inventory():
    from ..timing_confirmation.prospective import confirm

    f = confirm.f
    lock, link = f.read(f.MANIFEST), f.read(confirm.INTEGRATION)
    artifacts = confirm.artifact_hashes(lock)
    assert sha(f.MANIFEST) == link["historical_manifest_sha256"] == confirm.PARENT_SHA
    assert (
        sha(confirm.INTEGRATION)
        == "8f35a197a3d96a04b6e512311d9ddac12fbf97b09616671698088d4685e04bf1"
    )
    assert f.versions() == lock["runtime"] and Path(sys.prefix).resolve() == Path(".venv").resolve()
    assert f.sha(confirm.SCRIPTS) == link["integration_sha256"]
    f.verify(lock["source_sha256"])
    f.verify(artifacts)
    for script in ("run.sh", "confirm.sh"):
        subprocess.run(["sh", "-n", f.HERE / script], check=True)
    return dict(
        model_files=len(artifacts),
        sources=len(lock["source_sha256"]),
        integration_files=len(confirm.SCRIPTS),
        runtime=f.versions(),
        inference=False,
    )


def frozen_inputs():
    assert sha(MANIFEST) == JULY
    lock = json.loads(MANIFEST.read_text())
    files = [
        *economics.INPUTS,
        *factual.inputs(),
        PILOT,
        ACTIONS,
        DATA / "full_control/manifest.json",
    ]
    used = checksums(files)
    pinned = {**lock["inputs"], **lock["outputs"]}
    for path, digest in used.items():
        if pinned[path] != digest:
            raise ValueError(f"Frozen July input changed: {path}")
    for path, digest in lock["code_and_protocol"].items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Original code or protocol changed: {path}")
    return dict(
        manifest=str(MANIFEST),
        sha256=JULY,
        verified_files=len(used),
        benchmark=lock["benchmark"],
        sha256_used=sha_list(used),
    )


def sha_list(used):
    # The original manifest already carries the individual hashes of all local RPC responses.
    import hashlib

    return hashlib.sha256(json.dumps(used, sort_keys=True).encode()).hexdigest()


def pilot():
    start = time.perf_counter()
    plans = pd.read_parquet(
        PILOT, filters=[("policy", "in", list(admission.ARMS)), ("evaluator", "==", "history")]
    )
    actions = pd.read_parquet(ACTIONS, filters=[("origin", "in", plans.origin.unique().tolist())])
    raises = admission.paths(actions, plans)
    assert plans.origin.nunique() == 32 and len(raises) == 480
    print(
        f"Pilot July 19: 32 origins, 480 raises in {time.perf_counter() - start:.3f}s", flush=True
    )
    return dict(day="2026-07-19", origins=32, raise_rows=len(raises))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("Python assertions must be enabled")
    start = time.perf_counter()
    data = dict(
        scope="Ethereum mainnet 2026-07-06..21 UTC; retrospective",
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        frozen=frozen_inputs(),
        timing=timing_inventory(),
        pilot=pilot(),
    )
    with TemporaryDirectory(dir=DATA) as tmp:
        stage = Path(tmp)
        data["support"] = factual.run(stage)
        data["admission"] = admission.run(stage)
        data["scenarios"] = economics.run(stage)
        data["source_count"] = "not obtained; templates tested on synthetic data only"
        data["code"] = checksums(
            [
                *HERE.glob("*.py"),
                HERE / "run.sh",
                HERE / "count.sql",
                *Path("tests").glob("test_execution_*.py"),
                DOC / "manifest_conferma_timing.json",
                DOC / "manifest_integrazione_timing.json",
                DOC / "pilot_rialzi_eseguibili.md",
                DOC / "report_rialzi_eseguibili.md",
                HERE.parent / "full_control/solver.py",
            ]
        )
        data["outputs"] = {p.name: sha(p) for p in stage.glob("*.csv")}
        (stage / "manifest.json").write_text(
            json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
        if args.verify:
            for path in stage.iterdir():
                if sha(path) != sha(OUT / path.name):
                    raise ValueError(f"Mismatch: {path.name}")
        else:
            OUT.mkdir(exist_ok=True)
            for path in [*stage.glob("*.csv"), stage / "manifest.json"]:
                path.replace(OUT / path.name)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        f"PASS {OUT}: {data['scenarios']['scenario_rows_checked']} rows, "
        f"{time.perf_counter() - start:.2f}s, max RSS {rss} (bytes on macOS)"
    )


if __name__ == "__main__":
    main()
