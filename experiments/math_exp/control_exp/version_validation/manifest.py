"""Fingerprint the allowlisted July inputs, local code and outputs from the complete run."""

import argparse
import hashlib
import json
import platform
import subprocess
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path("experiments/math_exp/control_exp/version_validation")
DATA = Path("outputs/control_exp")
OUT = DATA / "version_validation"
MANIFEST = OUT / "manifest.json"
DOC = Path("docs/math_dev")
FROZEN = (
    DATA / "e2e_validation/frozen_audit/before.json",
    DATA / "e2e_validation/manifest.json",
    DATA / "full_control/manifest.json",
)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def checksums(paths):
    return {str(p): sha(p) for p in sorted(set(paths))}


def inputs():
    hist = DATA / "e2e_validation/histories"
    paths = [
        *FROZEN,
        hist / "landmarks.parquet",
        hist / "observed_increases.csv",
        DATA / "end_to_end/cohort/blocks.parquet",
        DATA / "end_to_end/cohort/episodes.parquet",
        DATA / "end_to_end/execution/configuration.json",
        DATA / "end_to_end/execution/hazard_surface.parquet",
        DATA / "e2e_validation/survival/selection.json",
        DATA / "e2e_validation/survival/surface.parquet",
        DATA / "e2e_validation/survival/predictions_test.parquet",
        DATA / "full_control/test/frontier.csv",
        DATA / "full_control/validation/matching.json",
        DATA / "mempool_pilot/2026-07-19/phase7_5/configuration.json",
        DOC / "math_correction.md",
        DOC / "protocollo_controllo_candidati.md",
        DOC / "protocollo_validazione_contributo_bellman.md",
        Path("uv.lock"),
    ]
    for stage in ("pilot", "validation", "test"):
        paths.extend(
            [
                DATA / f"full_control/{stage}/origins.parquet",
                DATA / f"full_control/{stage}/run.json",
            ]
        )
    for n in range(6, 22):
        day = f"2026-07-{n:02}"
        directory = DATA / ("mempool_pilot" if n == 19 else "phase7_6/days") / day
        paths.extend(
            [
                directory / "full_audit.json",
                directory / f"{day}.csv.zip",
                hist / f"all_alternatives_{day}.parquet",
                hist / f"events_{day}.parquet",
                *directory.glob("phase3_rpc_*.json"),
                *directory.glob("rpc_*.json"),
            ]
        )
        if n in (20, 21):
            paths.append(hist / f"pairs_{day}.parquet")
    return paths


def frozen_overlaps(digests):
    matches = {}
    for path in FROZEN:
        lock = json.loads(path.read_text())
        if "files" in lock:
            lock = lock["files"]
        elif "inputs" in lock:
            lock = {**lock["inputs"], **lock["outputs"]}
        matched = lock.keys() & digests.keys()
        if not matched or any(digests[k] != lock[k] for k in matched):
            raise ValueError(f"Original July files differ from {path}")
        matches[str(path)] = len(matched)
    return matches


def verify_version_payments():
    """Rebuild the accounts from the published cause-specific first-hit masses."""
    blocks = pd.read_parquet(
        DATA / "end_to_end/cohort/blocks.parquet",
        columns=["parent_height", "base_wei", "timestamp"],
    ).set_index("parent_height")
    parameters = json.loads(
        (DATA / "mempool_pilot/2026-07-19/phase7_5/configuration.json").read_text()
    )
    m = parameters["penalties_wei"]["4"] / 1e9
    table = pq.ParquetFile(OUT / "replay/test/version_masses.parquet")
    worst = 0.0
    for batch in table.iter_batches(batch_size=16384):
        f = batch.to_pandas()
        inc = np.zeros(len(f))
        price = np.zeros(len(f))
        duration = np.zeros(len(f))
        seconds = np.zeros(len(f))
        for j in range(1, 6):
            slot = f[[f"inc_slot{j}_version{v}" for v in range(1, j + 1)]].to_numpy()
            bids = f[[f"q_{v}" for v in range(1, j + 1)]].to_numpy()
            assert (slot >= 0).all() and not ((slot > 0) & (bids < 0)).any()
            np.testing.assert_allclose(f[f"reach_{j}"], 1 - inc, atol=1e-14, rtol=0)
            child = blocks.loc[f.origin + j]
            price += (slot * (bids + child.base_wei.to_numpy()[:, None])).sum(axis=1) / 1e9
            weight = slot.sum(axis=1)
            duration += weight * j
            seconds += weight * (child.timestamp.to_numpy() - f.cutoff_ms.to_numpy() / 1000)
            inc += weight
        leftover = 1 - inc
        for field, expected in {
            "inclusion": inc,
            "terminal_mass": leftover,
            "paid": price,
            "objective": price + m * leftover,
            "penalty": m * leftover,
            "mass_steps": duration,
            "wait": duration + 5 * leftover,
            "mass_seconds": seconds,
        }.items():
            residual = float(np.max(np.abs(f[field] - expected)))
            if residual > 1e-12:
                raise ValueError(f"{field} differs from first-inclusion accounts by {residual}")
            worst = max(worst, residual)
    return {"scenario_rows_checked": table.metadata.num_rows, "max_balance_residual": worst}


def validate_outputs():
    inventory = pd.read_csv(OUT / "histories/inventory.csv")
    assert inventory.day.tolist() == [f"2026-07-{n:02}" for n in range(6, 22)]
    assert inventory.raw_rows.sum() == 22941840
    support = pd.read_csv(OUT / "support/curve.csv")
    assert (
        len(support.through.unique()) == 14
        and support.covered_share.between(0, 1.00000000001).all()
    )
    metrics = pd.read_csv(OUT / "replay/test/metrics.csv").query("period == 'all'")
    assert (
        metrics.n.eq(13141).all()
        and metrics.policy.nunique() == 6
        and metrics.scenario.nunique() == 5
    )
    assert (
        metrics.cost_per_included * metrics.inclusion - metrics.spend_per_origin
    ).abs().max() < 1e-12
    assert (metrics.penalty + metrics.spend_per_origin - metrics.objective).abs().max() < 1e-12
    for name in [
        "histories/episodes.parquet",
        "histories/versions.parquet",
        "histories/risk.parquet",
        "histories/raises.parquet",
        "support/actions.parquet",
        "calibration_versions_micro.parquet",
    ]:
        assert pq.ParquetFile(OUT / name).metadata.num_rows > 0
    assert (OUT / "support/supporto.png").is_file()
    for stage, folder in (("pilot", "pilot/"), ("test", "")):
        audit = json.loads((OUT / f"replay/{stage}/reconciliation.json").read_text())
        assert audit["support_sha256"] == sha(OUT / f"support/{folder}actions.parquet")
        assert audit["max_absolute_error"] == 0
    return dict(
        raw_rows=int(inventory.raw_rows.sum()),
        days=len(inventory),
        fit_prefixes=support.through.nunique(),
        economic_origins=int(metrics.n.iloc[0]),
        version_laws=metrics.scenario.nunique(),
        policies_with_mixture=metrics.policy.nunique(),
        **verify_version_payments(),
    )


def build():
    code = [
        *HERE.glob("*.py"),
        HERE / "reproduce.sh",
        *Path("tests").glob("test_version_validation*.py"),
        DOC / "protocollo_validazione_versioni.md",
        DOC / "protocollo_supporto_versioni.md",
        DOC / "protocollo_scenari_versioni.md",
        DOC / "report_validazione_versioni.md",
    ]
    # Preserve the local versions of shared scoring code used by the replayer.
    for rel in [
        "full_control/replay",
        "e2e_validation/economics",
        "e2e_validation/survival",
        "end_to_end/execution",
        "end_to_end/cohort",
        "end_to_end/study",
        "mempool_audit",
    ]:
        code.append(HERE.parent / (rel + ".py"))
    digests = checksums(inputs())
    outputs = [
        p
        for p in OUT.rglob("*")
        if p.is_file()
        and p != MANIFEST
        and p.suffix not in {".tmp", ""}
        and not p.name.startswith(".")
    ]
    return dict(
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        scope="offline Ethereum mainnet 2026-07-06..21 UTC; evaluation July 20..21 retrospective",
        benchmark=dict(
            predictor="MLP 64x4",
            deadline_blocks=5,
            gas=21000,
            penalty="archived M4",
            matching="full_control/validation/matching.json",
            inclusion_tolerance=0.001,
            latency_tolerance_blocks=0.25,
            expected_attempt_reference="history",
        ),
        runtime=dict(
            python=platform.python_version(),
            **{
                p: version(p)
                for p in ("numpy", "pandas", "pyarrow", "polars", "scipy", "matplotlib")
            },
        ),
        verified_counts=validate_outputs(),
        original_manifest_overlaps=frozen_overlaps(digests),
        source_types=dict(Counter(Path(k).suffix for k in digests)),
        inputs=digests,
        code_and_protocol=checksums(code),
        outputs=checksums(outputs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    actual = build()
    if args.verify:
        if actual != json.loads(MANIFEST.read_text()):
            raise ValueError(
                "Fingerprint inventory, environment or checks differ from the sealed run"
            )
    else:
        tmp = MANIFEST.with_suffix(".tmp")
        tmp.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
        tmp.replace(MANIFEST)
    print("Verified", actual["verified_counts"], flush=True)
