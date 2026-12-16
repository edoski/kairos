"""Fingerprint local dependencies, derived results and the exact code to reproduce them."""

import json
import platform
import subprocess
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

from . import support
from .replica import SRC, K, ex, fixtures
from .report import NAME, verify_pdf

HERE = Path(__file__).resolve().parent.relative_to(Path.cwd())
HASH = ex.study.sha
COMMAND = f"bash {HERE}/run.sh"
OLD = json.loads((ex.ARCHIVE / "manifest.json").read_text())


def dependencies():
    linked = {}
    for path, digest in {**OLD["inputs"], **OLD["outputs"]}.items():
        if path.endswith(
            (
                "test/origins.parquet",
                "test/frontier.csv",
                "test/paired.csv",
                "validation/matching.json",
                "rolling_actions.parquet",
                "kairos_ethereum_actions.parquet",
                "end_to_end/cohort/blocks.parquet",
                "episodes.parquet",
                "combination_64_price.pkl",
                "fit_64.pkl",
                "winner.pkl",
                "manifest_conferma_timing.json",
                "phase7_5/configuration.json",
                "feature_audit.json",
                "full_control/features.py",
                "full_control/replay.py",
                "full_control/solver.py",
                "end_to_end/bellman.py",
                "end_to_end/study.py",
                "end_to_end/cohort.py",
                "e2e_validation/economics.py",
                "e2e_validation/survival.py",
                "paper_timing_metrics.py",
            )
        ):
            assert HASH(Path(path)) == digest, path
            linked[Path(path)] = digest
    proof = json.loads((SRC / "sha256.json").read_text())
    for name, digest in proof["results"].items():
        assert HASH(SRC / name) == digest, name
    source = HERE.parent
    doc = Path("docs/math_dev")
    paths = [
        *linked,
        ex.ARCHIVE / "manifest.json",
        ex.DELAY,
        ex.DELAY.parent / "paired.csv",
        source / "version_validation/replay.py",
        source / "end_to_end/execution.py",
        source / "full_control/analysis.py",
        source / "full_control/study.py",
        Path("docs/KAIROS.md"),
        Path("AGENTS.md"),
        Path("uv.lock"),
        *Path("tests").glob("test_full_control_*.py"),
        *(
            doc / p
            for p in [
                "math_correction.md",
                "protocollo_controllo_candidati.md",
                "report_controllo_candidati.md",
                "report_rialzi_eseguibili.md",
            ]
        ),
        *(p.relative_to(Path.cwd()) for p in support.INPUTS),
        *(
            SRC.relative_to(Path.cwd()) / p
            for p in (
                "sha256.json",
                "frontiera.csv",
                "selection.json",
                "percorsi.parquet",
                "appaiati.csv",
                "sweep.csv",
                "inclusioni_comuni.csv",
            )
        ),
        *(source / "penalty_frontier" / p for p in ("config.json", "experiment.py", "verify.py")),
    ]
    return {str(p): HASH(p) for p in sorted(set(paths))}


def run(dest, verify):
    ex.check_inputs()
    fixtures()
    verify_pdf(dest)
    receipt = dest / "manifest.json"
    files = sorted(p for p in HERE.iterdir() if p.suffix in (".sh", ".py", ".tex", ".md"))
    source = {str(p): HASH(p) for p in files}
    inputs = dependencies()
    if verify:
        m = json.loads(receipt.read_text())
        assert m["source"] == source and m["inputs"] == inputs
        for p, digest in m["outputs"].items():
            assert HASH(dest / p) == digest, p
        assert (
            HASH(dest / "KAIROS_P50.zip") == (dest / "KAIROS_P50.zip.sha256").read_text().split()[0]
        )
        print(
            "PASS SHA-256",
            len(source),
            "sources",
            len(inputs),
            "inputs",
            len(m["outputs"]),
            "outputs",
        )
        return
    assert not receipt.exists()
    launcher = dest / "riproduci.sh"
    launcher.write_text(
        "#!/bin/bash\n# Dalla radice della copia locale KAIROS\nexec " + COMMAND + ' "$@"\n'
    )
    launcher.chmod(0o755)
    outputs = {
        str(p.relative_to(dest)): HASH(p)
        for p in sorted(dest.rglob("*"))
        if p.is_file() and not p.name.startswith(".") and p.suffix not in (".zip", ".sha256")
    }
    required = [
        NAME + ".pdf",
        NAME + ".md",
        "risultati.csv",
        "scorporo.csv",
        "confronti.csv",
        "eventi_instant.csv.gz",
        "eventi_delay_1.csv.gz",
        "eventi_original.csv.gz",
        "scorporo_origini.csv.gz",
        "conti_separati.csv",
        "pilot.csv",
        "replica.csv",
        *support.FILES,
        *(
            f"{name}.{ext}"
            for name in ("scorporo", "frontiera", "delta", "quota")
            for ext in ("svg", "png", "pdf")
        ),
    ]
    assert set(required) <= set(outputs)
    m = dict(
        branch=ex.CFG["branch"],
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        historical_head=OLD["head"],
        command=COMMAND,
        verify=COMMAND + " --verify " + str(dest),
        runtime=dict(
            python=platform.python_version(),
            cpu=platform.machine(),
            torch_threads=2,
            packages={
                k: version(k)
                for k in ("numpy", "pandas", "pyarrow", "torch", "matplotlib", "blockweaver")
            },
        ),
        cohort_utc=ex.CFG["cohort_utc"],
        validation="2026-07-19",
        fit_history="2026-07-06/18",
        protocol="protocollo_controllo_candidati.md",
        transfer=ex.CFG["transfer"],
        solver=ex.CFG["controller"],
        anchors_and_cutoffs=json.loads((dest / "audit.json").read_text()),
        grid="penalty_frontier/results/sweep.csv, M4 menu, 71 frozen M values",
        scenarios={
            "instant": "history",
            "delay_1": "history, one slot later for replacements only",
            "original": "original, instant, M4 and comparators",
        },
        rolling_pct=K,
        tip="min(rint(parent weighted P50 * pct/100),floor(M4)), wei/gas. Hold.",
        support="strict cell checks; q=0 unsupported in history",
        money="gwei/gas, H5; no terminal charges in spending",
        mixture=json.loads((SRC / "selection.json").read_text())["mix"],
        common="exact paired uniform per slot",
        inference=dict(seed=20261212, blocks_utc=16, hours=3, draws=5000, percentiles=[2.5, 97.5]),
        tolerance=dict(inclusion_pp=0.1, blocks=0.25),
        source=source,
        inputs=inputs,
        outputs=outputs,
    )
    receipt.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n")
    target = dest / "KAIROS_P50.zip"
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as z:
        for rel in [*outputs, "manifest.json"]:
            p = Path(rel)
            if len(p.parts) == 1 and p.suffix != ".parquet":
                z.write(
                    dest / rel,
                    rel,
                    compress_type=zipfile.ZIP_STORED if p.suffix == ".gz" else zipfile.ZIP_DEFLATED,
                )
        for p in files:
            z.write(p, str(p))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
    target.with_suffix(".zip.sha256").write_text(HASH(target) + "  " + target.name + "\n")
    print("PASS archive", target)


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--verify" in sys.argv)
