"""One fixed comparison on a new local Blockweaver Corpus, with no historical outcomes."""

import argparse
import gzip
import json
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from ...distributional_bellman.research_data import encoder_fit
from ...paper_ml_paths import fee_paths
from ...paper_timing_ml import digest
from ...predictive_error.audit import frozen
from .. import freeze as f
from .. import replay
from ..paired import paired
from .corpus import load_corpus

PARENT_SHA = "e16219b781ef3a13b29fbc958fe79c5ebfb7a99a4e88a9d5d576c91e3532d6fc"
INTEGRATION = f.DOCS / "manifest_integrazione_timing.json"
SCRIPTS = (f.HERE / "confirm.sh", Path(__file__).resolve(), Path(__file__).with_name("corpus.py"))
# Deliberately exclude historical Corpus, training arrays, validation and test outcomes.
ARTIFACTS = (
    f.LOCK,
    f.WINNER,
    f.OUTPUT / "selection.json",
    f.OUTPUT / "combination_64_price.pkl",
    f.OUTPUT / "fit_64.pkl",
    f.OUTPUT / "fit_64.json",
    f.ASSETS / "manifest.json",
    *(f.ASSETS / f"ethereum-k{k}.pte" for k in (5, 4, 3, 2)),
    *(f.VAL / f"{a}.pt" for a in f.ARMS),
    *(f.OUT / f"{a}.pkl.gz" for a in f.ARMS),
)


def artifact_hashes(lock):
    names = [str(p.relative_to(f.ROOT)) for p in ARTIFACTS]
    return {name: lock["input_sha256"][name] for name in names}


def load_models():
    if not __debug__ or digest(f.MANIFEST) != PARENT_SHA:
        raise ValueError("Richiesti assert Python attivi e manifest storico integro")
    lock = f.read(f.MANIFEST)
    if f.versions() != lock["runtime"]:
        raise ValueError(f"Versioni diverse dal manifest storico. Trovate {f.versions()}")
    f.verify(lock["source_sha256"])
    f.verify(artifact_hashes(lock))
    torch.set_num_threads(lock["torch_threads"])
    models = {"base": frozen(f.WINNER)}
    for arm in f.ARMS:
        with gzip.open(f.OUT / f"{arm}.pkl.gz", "rb") as stream:
            models[arm] = pickle.load(stream)
    return models, encoder_fit()


def infer(blocks):
    """Run the same four policies before exposing any of the five scoring prices."""
    models, fit = load_models()
    result = replay.decide(blocks, models, fit)
    rows = np.arange(20, len(blocks) - 5)
    heights = blocks.block_number.to_numpy()[rows]
    offsets = result["offsets"]
    if set(offsets) != set(replay.POLICIES):
        raise ValueError(f"Policy assente o inattesa alla prima origine {heights[0]}")
    for arm, off in offsets.items():
        if off.shape != rows.shape or off.dtype.kind not in "iu":
            raise ValueError(f"{arm} disallineata. Prima origine {heights[0]}")
        invalid = (off < 1) | (off > 5)
        if arm in f.BELL:
            invalid |= ~np.isfinite(result["q"][arm]).all(axis=1)
        if invalid.any():
            raise ValueError(f"Decisioni non valide per {arm} alle altezze {heights[invalid][:4]}")
    prices = fee_paths(blocks, rows)
    outcomes = replay.outcomes(prices, offsets)
    frame = pd.DataFrame(
        dict(parent=heights, ts=blocks.timestamp.to_numpy()[rows], band=result["bands"] + 1)
    )
    frame[[f"fee{i}" for i in range(1, 6)]] = prices
    return pd.concat([frame, outcomes], axis=1)


NAMES = dict(
    activity="TCN con attività",
    tcn="TCN senza i tre profili",
    base="Bellman MLP 64×4",
    kairos="KAIROS rolling",
)
VERDICTS = dict(
    lower_cost="Evidenza di minor costo della TCN con attività sul campione",
    higher_cost="Evidenza di maggior costo della TCN con attività sul campione",
    inconclusive="Esito inconcludente. L'intervallo comprende o tocca zero",
)


def reduce_cohort(frame, *, fixture):
    delta = (frame.activity_cost - frame.kairos_cost).to_numpy()
    result = paired(frame.ts.to_numpy(), delta)
    daily = pd.DataFrame(result.pop("daily"))
    if fixture:
        result["verdict"] = None
    n = len(frame)
    metrics = {}
    for arm in replay.POLICIES:
        total = sum(map(int, frame[arm + "_cost"]))
        metrics[arm] = dict(
            total_wei=total,
            cost_wei=total / n,
            regret_wei=sum(map(int, frame[arm + "_regret"])) / n,
            accuracy=float(frame[arm + "_hit"].mean()),
        )
    net = metrics["activity"]["total_wei"] - metrics["kairos"]["total_wei"]
    if sum(map(int, daily.sum_delta_wei)) != net or daily.n.sum() != n:
        raise ValueError("Somme giornaliere discordanti dalle origini")
    result.update(
        policy=metrics,
        delta_pct=100 * net / metrics["kairos"]["total_wei"],
        unit="wei/gas",
        primary="activity - kairos",
        primary_days=3,
        kind="fixture" if fixture else "confirmation",
        excluded=0,
    )
    return result, daily


def summary(result):
    verdict = result["verdict"]
    headline = (
        "Fixture sintetica · nessun verdetto di mercato" if verdict is None else VERDICTS[verdict]
    )
    lines = [
        f"# {headline}",
        "",
        f"1 gennaio – 14 febbraio 2027 UTC · {result['n']} origini comuni · 0 escluse.",
        "",
        "TCN con attività meno KAIROS rolling. "
        f"Δ = {result['delta_wei']:+.10g} wei/gas ({result['delta_pct']:+.8g}%).",
        "",
        "| Policy | Costo medio (wei/gas) | Regret medio (wei/gas) | Primo minimo |",
        "|---|---:|---:|---:|",
    ]
    for arm, name in NAMES.items():
        row = result["policy"][arm]
        lines.append(
            f"| {name} | {row['cost_wei']:.4f} | {row['regret_wei']:.4f} | {row['accuracy']:.4%} |"
        )
    lines.extend(["", "IC 95% appaiati in wei/gas, 5.000 repliche, seed 2026.", ""])
    for span, label in (
        ("3", "Primario a tre giorni"),
        ("1", "Controllo a un giorno"),
        ("7", "Controllo a sette giorni"),
    ):
        lo, hi = result["ci95_wei_by_span_days"][span]
        lines.append(f"- {label} [{lo:+.10g}, {hi:+.10g}]")
    return "\n".join(lines) + "\n"


def publish(dest, frame, daily, result, manifest):
    """No published file before all checks. A repeat must match the complete evidence."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "complete"
        stage.mkdir()
        frame.to_parquet(stage / "origins.parquet", index=False)
        daily.to_csv(stage / "daily.csv", index=False)
        (stage / "summary.md").write_text(summary(result))
        (stage / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        manifest["output_sha256"] = {p.name: digest(p) for p in sorted(stage.iterdir())}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        if dest.exists():
            if {p.name for p in dest.iterdir()} != {p.name for p in stage.iterdir()}:
                raise FileExistsError(f"Evidenza diversa o incompleta in {dest}")
            for path in stage.iterdir():
                if digest(path) != digest(dest / path.name):
                    raise FileExistsError(
                        f"Evidenza diversa, nessuna sovrascrittura di {dest / path.name}"
                    )
        else:
            stage.rename(dest)


def run(directory, output, *, fixture=False):
    binding = f.read(INTEGRATION)
    if binding["historical_manifest_sha256"] != PARENT_SHA:
        raise ValueError("Manifest di integrazione non collegato al congelamento storico")
    if binding["integration_sha256"] != f.sha(SCRIPTS):
        raise ValueError("Impronte del codice di integrazione mancanti o diverse")
    signature_code = digest(INTEGRATION)
    blocks, corpus, signature = load_corpus(directory, fixture=fixture)
    name = ("fixture-" if fixture else "") + corpus["dataset_id"]
    destination = output / name
    if destination.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Gli output devono rimanere fuori dal Corpus")
    frame = infer(blocks)
    result, daily = reduce_cohort(frame, fixture=fixture)
    if signature_code != digest(INTEGRATION) or PARENT_SHA != digest(f.MANIFEST):
        raise ValueError("Manifest cambiato durante il replay")
    lock = f.read(f.MANIFEST)
    manifest = dict(
        kind=result["kind"],
        corpus=corpus,
        corpus_manifest_sha256=signature,
        integration_manifest_sha256=signature_code,
        **binding,
        model_sha256=artifact_hashes(lock),
        runtime=f.versions(),
        utc_half_open=lock["confirmation_utc_half_open"],
        bootstrap=lock["inference"],
        timing=lock["timing"],
        primary=lock["primary"],
        units=lock["units"],
        support=[int(blocks.block_number.iloc[i]) for i in (0, -1)],
        parent_heights=[int(frame.parent.iloc[i]) for i in (0, -1)],
        parent_seconds_utc=[int(frame.ts.iloc[i]) for i in (0, -1)],
        candidate_origins=len(blocks) - 25,
        included=len(frame),
        excluded=0,
        gaps_over_12_seconds=int((np.diff(frame.ts) > 12).sum()),
    )
    publish(destination, frame, daily, result, manifest)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="Directory UUID Blockweaver")
    parser.add_argument("--output", type=Path, required=True, help="Radice delle evidenze")
    parser.add_argument("--fixture", action="store_true", help="Solo fixture sintetica registrata")
    args = parser.parse_args()
    try:
        dest = run(args.corpus, args.output, fixture=args.fixture)
    except (ValueError, OSError, ArithmeticError, AssertionError) as exc:
        parser.exit(1, f"STOP · nessun verdetto pubblicato. {exc}\n")
    print(f"Evidenze verificate in {dest}")
    if args.fixture:
        print("PASS fixture sintetica. Nessun verdetto di mercato.")
    else:
        print((dest / "summary.md").read_text())


if __name__ == "__main__":
    main()
