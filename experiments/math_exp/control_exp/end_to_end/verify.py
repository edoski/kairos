"""Reconcile deliverables to row-level replay and record their local SHA-256."""

import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .study import INC, MAIN, OUT, PACKAGE


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze():
    files = [
        Path("docs/math_dev/protocollo_end_to_end.md"),
        Path("docs/math_dev/math_correction.md"),
        Path("outputs/control_exp/mempool_pilot/2026-07-19/phase7_5/configuration.json"),
        Path("outputs/control_exp/distributional_bellman/selection.json"),
        Path("outputs/control_exp/paper_timing/kairos_ethereum_actions.json"),
        OUT / "cohort/manifest.json",
        OUT / "cohort/episodes.parquet",
        OUT / "execution/hazard_surface.parquet",
        OUT / "execution/configuration.json",
        OUT / "laurent/freeze.json",
        OUT / "replay/validation/matching.json",
    ]
    dataset = {
        "inputs": {str(p): digest(p) for p in files},
        "versions": {
            v: version(v) for v in ["numpy", "scipy", "pandas", "pyarrow", "torch", "blockweaver"]
        },
        "platform": platform.platform(),
        "python": sys.version,
        "counts": {"validation": 1956, "test": 13141},
        "seed_crn": 20261211,
        "seed_bootstrap": 2026,
        "horizon": 5,
        "gas": 21000,
    }
    path = OUT / "specification.json"
    if path.exists() and json.loads(path.read_text())["inputs"] != dataset["inputs"]:
        raise ValueError("Frozen dependency changed; reproduce under a separate checkout.")
    path.write_text(json.dumps(dataset, indent=2) + "\n")


def verify():
    spec = json.loads((OUT / "specification.json").read_text())
    for name, expected in spec["inputs"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Freeze digest mismatch {name}")
    summaries = []
    for role, expected in spec["counts"].items():
        path = OUT / "replay" / role
        table = pd.read_parquet(path / "exact.parquet")
        rows = table.groupby("policy").size()
        if not (rows == expected).all() or table.duplicated(["origin", "policy"]).any():
            raise ValueError("Unexpected count")
        assert pd.to_datetime(table.day).dt.year.eq(2026).all()
        counts = table[INC].sum(axis=1)
        assert np.all(table[INC].to_numpy() >= 0) and counts.max() <= 1 + 1e-12
        run = json.loads((path / "run.json").read_text())
        assert digest(path / "exact.parquet") == run["result_sha256"]
        np.testing.assert_allclose((1 - counts) * (run["M_wei"] / 1e9), table.penalty, atol=1e-12)
        for key in ["base_paid", "priority_paid", "penalty"]:
            assert np.all(table[key] >= -1e-12)
        summaries.append(dict(role=role, n=expected, policies=len(rows)))
    exact = pd.read_parquet(OUT / "replay/test/exact.parquet")
    s = pd.read_csv(OUT / "analysis/summary.csv").set_index("policy")
    for policy, rows in exact.groupby("policy"):
        target = s.loc[policy]
        np.testing.assert_allclose(
            (rows.base_paid + rows.priority_paid + rows.penalty).mean(), target.objective
        )
    if set(MAIN) - set(s.index):
        raise ValueError("Missing primary policy")
    root = Path.cwd()
    files = [p for p in PACKAGE.iterdir() if p.suffix in {".py", ".cpp", ".json", ".ipynb", ".sh"}]
    files += list(Path("tests").glob("test_end_to_end*.py"))
    docs = Path("docs/math_dev")
    for pattern in [
        "*end_to_end*.md",
        "audit_bellman_completo.md",
        "audit_rolling_p50.md",
        "audit_laurent_brotcorne_fortz.md",
        "handoff_2026_12_09_timing_e_inclusione.md",
        "roadmap_controllo_ottimo_mempool.md",
    ]:
        files.extend(docs.glob(pattern))
    files += list(OUT.rglob("*"))
    files = sorted(
        p
        for p in files
        if p.is_file() and p.suffix not in {".log", ".tmp"} and p.name != "verification.json"
    )
    hashes = {str(p.relative_to(root) if p.is_absolute() else p): digest(p) for p in files}
    (OUT / "verification.json").write_text(
        json.dumps(dict(checks=summaries, files=hashes), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "verify", "check"])
    stage = parser.parse_args().stage
    if stage == "check":
        product = json.loads((OUT / "verification.json").read_text())
        for name, expected in product["files"].items():
            if digest(Path(name)) != expected:
                raise ValueError(f"Delivery digest differs: {name}")
        print(f"Verified {len(product['files'])} files")
    elif stage == "freeze":
        freeze()
    else:
        verify()
