"""Reproduce the offline audit from the checkout root."""

import argparse
import platform
import resource
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from . import checks, figures, match, raw, replay
from .replay import OUT, old

CODE = Path(__file__).parent.relative_to(Path.cwd())
DAYS = raw.DAYS


def checkfiles(mapping):
    for name, value in mapping.items():
        if old.sha(name) != value:
            raise ValueError(f"Fingerprint changed: {name}")


def inputs():
    assert old.sha(old.OUT / "manifest.json") == old.ANCHOR
    master = old.read(old.OUT / "manifest.json")
    wanted = {}
    for section in ("inputs", "products", "sources"):
        for name, value in master[section].items():
            if any(
                part in name
                for part in (
                    "/cohort/blocks.parquet",
                    "/cohort/episodes.parquet",
                    "/e2e_validation/survival/",
                    "/joint_economic/matching.json",
                    "/joint_economic/config.json",
                    "/joint_economic/data/validation/",
                    "/joint_economic/data/test/",
                    "/joint_economic/data/manifest.json",
                    "/joint_economic/analysis.py",
                    "/joint_economic/replay.py",
                )
            ) or (
                "/joint_economic/episodes/" in name
                and any(old.key(k, s) + "__" in name for k in old.COMP for s in [43, 44])
            ):
                wanted[name] = value
    assert len(wanted) >= 30
    audit = old.read(old.DEST / "manifest.json")
    wanted[str(old.DEST / "replica.csv")] = audit["products"]["replica.csv"]
    wanted[str(old.OUT / "manifest.json")] = old.ANCHOR
    for name, value in audit["inputs"].items():
        if name.endswith(
            (
                "audit_miscela_b.py",
                "execution/configuration.json",
                "execution/hazard_surface.parquet",
            )
        ):
            wanted[name] = value
    for day in DAYS:
        directory = raw.directory(day)
        for file in ("extension_plan.json", "candidates.jsonl.gz"):
            wanted[str(directory / file)] = old.sha(directory / file)
    checkfiles(wanted)
    return wanted


def checkpoint(day, h, smoke=False):
    dest = OUT / ("smoke" if smoke else day)
    source = {
        str(f): old.sha(f)
        for f in (
            CODE / "raw.py",
            CODE.parent / "mempool_replay.py",
            CODE.parent / "version_validation/history_sources.py",
            OUT / "freeze.json",
        )
    }
    if not dest.exists():
        t = time.perf_counter()
        with TemporaryDirectory(dir=OUT) as tmp:
            work = Path(tmp) / day
            work.mkdir()
            raw.extract(day, h, work)
            old.eq(pd.read_csv(work / "parents.csv").parent_height, h)
            checkfiles(source)
            old.save(
                work / "ok.json",
                dict(
                    seconds=time.perf_counter() - t,
                    source=source,
                    products={f.name: old.sha(f) for f in work.iterdir()},
                ),
            )
            work.rename(dest)
    ok = old.read(dest / "ok.json")
    assert ok["source"] == source
    checkfiles({dest / name: sha for name, sha in ok["products"].items()})
    checkfiles(old.read(dest / "sources.json")["inputs"])
    risk = pd.read_parquet(dest / "risk.parquet")
    parents = pd.read_csv(dest / "parents.csv").assign(day=day)
    old.eq(parents.parent_height, h)
    assert len(risk) == parents.first_cutoff.sum() and risk.parent_height.isin(h).all()
    print(dest, len(h), len(risk), round(ok["seconds"], 2), "s", flush=True)
    return risk, parents


def data():
    tape = old.data.load("test")
    h = tape["origins"]
    assert (len(h), h[0], h[-1]) == (11928, 25572012, 25584540)
    assert set(tape["day"]) == set(DAYS)
    smoke = checkpoint(DAYS[0], h[:64], True)
    daily = []
    for day, n in zip(DAYS, [5353, 6575], strict=True):
        origins = h[tape["day"] == day]
        assert len(origins) == n
        x = checkpoint(day, origins)
        if not daily:
            for small, full in zip(smoke, x, strict=True):
                keys = ["parent_height"] + (["tx_hash"] if "tx_hash" in small else [])
                pd.testing.assert_frame_equal(
                    small.sort_values(keys, ignore_index=True),
                    full.iloc[: len(small)].sort_values(keys, ignore_index=True),
                    check_dtype=False,
                )
        daily.append(x)
    risk, parents = (pd.concat(frames, ignore_index=True) for frames in zip(*daily, strict=True))
    old.eq(parents.parent_height, h)
    old.eq(parents.cutoff_ms, tape["cutoff_ms"])
    return risk, parents


def run(wanted):
    replay.freeze()
    risk, parents = data()
    checks.audit(risk, parents)
    checks.visibility(parents)
    contrasts, pp, cover = match.analyze(risk, parents)
    assert len(cover) == 11928 * 4
    primary = contrasts.query('day=="all" and width==20 and window=="fresh"').iloc[0]
    if primary.pairs != 0:
        raise ValueError("Primary support changed: review the documented verdict")
    replay.stress(contrasts, pp)
    checks.pilot()
    figures.plot()
    print(
        contrasts.query('day=="all" and width==20')[
            ["window", "pairs", "paired_parents", "adjusted_pp"]
        ]
    )
    for day in DAYS:
        wanted.update(old.read(OUT / day / "sources.json")["inputs"])
    checkfiles(wanted)
    sources = [
        *sorted(CODE.glob("*.py")),
        CODE / "run.sh",
        replay.PROTOCOL,
        CODE.parent / "mempool_replay.py",
        CODE.parent / "version_validation/history_sources.py",
        CODE.parent / "e2e_validation/survival.py",
        CODE.parent / "version_validation/replay.py",
    ]
    products = {
        str(f.relative_to(OUT)): old.sha(f)
        for f in sorted(OUT.rglob("*"))
        if f.is_file() and f.name != "manifest.json"
    }
    manifest = dict(
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        python=platform.python_version(),
        device="cpu",
        dates=DAYS,
        origins=11928,
        dependencies={
            k: version(k)
            for k in ["numpy", "pandas", "pyarrow", "polars", "scipy", "matplotlib", "torch"]
        },
        peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        freeze=old.read(OUT / "freeze.json"),
        endpoint="initial signed hash in h+1",
        estimand="B-A, equal weight per represented B parent",
        decision="non identificabile",
        primary_matches=int(primary.pairs),
        reason="No as-of pairs under the primary protocol",
        validation=dict(n=1188, first=25570799, last=25571986),
        scenarios=list(old.SCENARIOS),
        bootstrap=dict(seed=20261212, hours=3, replicates=5000, include_empty=True),
        as_of="A.cutoff_ms <= B.cutoff_ms; no reuse",
        profiles=match.WINDOWS,
        bands_pct=match.WIDTHS,
        primary=["fresh", 20],
        inputs=wanted,
        sources={str(f): old.sha(f) for f in sources},
        products=products,
    )
    old.save(OUT / "manifest.json", manifest)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Rebuild from ZIP in temporary storage and compare"
    )
    opt = parser.parse_args()
    wanted = inputs()
    if not opt.verify:
        run(wanted)
        return
    original = OUT
    manifest = old.read(original / "manifest.json")
    checkfiles(manifest["inputs"])
    checkfiles(manifest["sources"])
    checkfiles({original / file: sha for file, sha in manifest["products"].items()})
    with TemporaryDirectory() as folder:
        OUT = replay.OUT = checks.OUT = match.OUT = figures.OUT = Path(folder)
        run(wanted)
        fresh = old.read(OUT / "manifest.json")
        assert fresh["inputs"] == manifest["inputs"]
        for file, digest in manifest["products"].items():
            if file.endswith("ok.json"):  # independent elapsed time
                continue
            if file.endswith("parquet"):

                def read(root, file=file):
                    return pd.read_parquet(root / file).sort_values(
                        ["parent_height", "tx_hash"], ignore_index=True
                    )

                pd.testing.assert_frame_equal(read(OUT), read(original))
            else:
                assert old.sha(OUT / file) == digest, file
        print("Verified raw checkpoints, analyses, threshold lock and figures.")


if __name__ == "__main__":
    main()
