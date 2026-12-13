"""Snapshot and verify the delivered benchmark alongside the frozen July result manifests."""

import argparse
import json
from pathlib import Path

from .calibrated import OUT, hashfile

BASE = OUT.parent
DEST = BASE / "manifest.json"
CODE = Path("experiments/math_exp/control_exp/laurent_benchmark")
DOCS = Path("docs/math_dev")


def inventory():
    files = [
        *(p for p in BASE.rglob("*") if p.is_file()),
        *CODE.glob("*.py"),
        *CODE.glob("*.ipynb"),
        CODE / "reproduce.sh",
        *Path("tests").glob("test_lbf*.py"),
        *(
            DOCS / f
            for f in (
                "report_benchmark_laurent.md",
                "benchmark_laurent_metodo_e_dati.md",
                "protocollo_benchmark_laurent.md",
                "audit_riproducibilita_laurent_2022.md",
                "ottimizzazione_spese_transazione_blockchain.pdf",
                "math_correction.md",
            )
        ),
        Path("uv.lock"),
        BASE.parent / "end_to_end/verification.json",
        BASE.parent / "e2e_validation/manifest.json",
    ]
    return {
        str(p): hashfile(p)
        for p in sorted(set(files))
        if p != DEST and not p.name.startswith(".") and p.suffix != ".tmp"
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["record", "verify"])
    actual = inventory()
    if parser.parse_args().mode == "record":
        dest = DEST.with_suffix(".tmp")
        dest.write_text(json.dumps(actual, indent=2) + "\n")
        dest.replace(DEST)
    else:
        expected = json.loads(DEST.read_text())
        delta = [p for p in actual.keys() | expected.keys() if actual.get(p) != expected.get(p)]
        if delta:
            raise ValueError(f"{len(delta)} files differ from snapshot: {delta[:8]}")
    print(f"{len(actual)} files in the release inventory")
