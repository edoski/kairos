"""Apply four frozen Bellmans and KAIROS to the independent 45-day Ethereum Corpus."""

import argparse
import json
import pickle
import tempfile
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
import polars as pl
import torch

from kairos.corpus import BlockFrame, load_corpus_blocks, open_corpus_dataset

from ..distributional_bellman import research_data, research_study
from ..distributional_bellman import study as old_study
from ..paper_timing_cohort import DATASET_ID, paper_origins
from ..stopping_metrics import _draw_counts
from . import backward, data, study
from .evaluation import evaluate
from .inference import frozen_state

OLD = ("prototype32_four_bands", "sequential32", "refined64")


def family_intervals(fees, timestamps, offsets, winner):
    """Four prespecified paired comparisons, same UTC-day draws and per-origin estimand."""
    names = (*OLD, winner)
    if len(set(names)) != 4 or set(offsets) != {"kairos", *names}:
        raise ValueError("Need the four registered Bellmans and KAIROS")
    n = len(fees)
    when, fees = np.asarray(timestamps), np.asarray(fees)
    if fees.shape != (n, 5) or when.shape != (n,) or not n or fees.dtype.kind not in "iu":
        raise ValueError("Need matched five-column integer fees and UTC seconds")
    days, ids, counts = np.unique(when // 86_400, return_inverse=True, return_counts=True)
    if len(days) != 45 or np.any(np.diff(days) != 1):
        raise ValueError("Need 45 consecutive UTC days")
    selected = {}
    for key, offset in offsets.items():
        offset = np.asarray(offset)
        if (
            offset.shape != (n,)
            or offset.dtype.kind not in "iu"
            or np.any((offset < 1) | (offset > 5))
        ):
            raise ValueError(f"Invalid one-based actions for {key}")
        selected[key] = fees[np.arange(n), offset.astype(np.int64) - 1].astype(np.int64)
    records = []
    for span in (1, 3):
        draws = _draw_counts(len(days), span, 5000, 2026)
        for name in names:
            delta = selected[name] - selected["kairos"]
            daily = np.bincount(ids, weights=delta, minlength=len(days))
            samples = (draws @ daily) / (draws @ counts)
            lo, hi = np.quantile(samples, [0.05 / (2 * len(names)), 1 - 0.05 / (2 * len(names))])
            lo95, hi95 = np.quantile(samples, [0.025, 0.975])
            records.append(
                dict(
                    candidate=name,
                    reference="kairos",
                    n=n,
                    span_days=span,
                    delta_wei=delta.mean(),
                    lower95=lo95,
                    upper95=hi95,
                    lower_simultaneous=lo,
                    upper_simultaneous=hi,
                    primary=span == 1,
                    superior_primary=(hi < 0) if span == 1 else None,
                )
            )
    return pd.DataFrame(records)


def archived_offsets(blocks, rows, source, seq, ref):
    heights = blocks.block_number.to_numpy()[rows]
    offsets = {}
    development = research_data.development_blocks()
    for name, spec in zip(OLD[:2], (old_study.candidates()[0], seq["winner"]), strict=True):
        decision = old_study.infer(blocks, rows, development, spec)
        if name == "prototype32_four_bands":
            # The original donor tree preserves positional order and has no height column.
            np.testing.assert_array_equal(decision.index, np.arange(len(heights)))
        else:
            np.testing.assert_array_equal(decision.parent_height, heights)
        offsets[name] = decision.offset.to_numpy()
    with (research_data.RESULTS / "winner.pkl").open("rb") as stream:
        kernel = pickle.load(stream)
    parents = np.arange(rows[0], rows[-1] + 4)
    signals = research_data.features(blocks, parents, research_data.encoder_fit(ref["encoder"]))
    decision = research_study.replay(blocks, rows, signals, kernel, ref["spec"])
    np.testing.assert_array_equal(decision.parent_height, heights)
    offsets["refined64"] = decision.offset.to_numpy()
    offsets["kairos"] = old_study.benchmark(source, heights)
    return offsets


def audit_validation():
    """Rebuild the four published policies on the first 1,024 held-out development origins."""
    blocks = data.read_blocks("validation")
    rows = paper_origins(blocks, "validation")[:1024]
    heights = blocks.block_number.to_numpy()[rows]
    source = BlockFrame(pl.from_pandas(blocks), chain_id=1)
    offsets = archived_offsets(
        blocks, rows, source, old_study.verify_lock(), research_study.verified()
    )
    filters = [("parent_height", ">=", int(heights[0])), ("parent_height", "<=", int(heights[-1]))]
    saved = []
    for folder in (old_study.OUTPUT, research_data.RESULTS):
        frame = pd.read_parquet(
            folder / "decisions_validation.parquet",
            columns=["parent_height", "previous", "winner", "kairos"],
            filters=filters,
        )
        np.testing.assert_array_equal(frame.parent_height, heights)
        saved.append(frame)
    original, refined = saved
    np.testing.assert_array_equal(original.winner, refined.previous)
    np.testing.assert_array_equal(original.kairos, refined.kairos)
    expected = (original.previous, refined.previous, refined.winner, refined.kairos)
    errors = {
        name: int(np.count_nonzero(offsets[name] != action.to_numpy()))
        for name, action in zip((*OLD, "kairos"), expected, strict=True)
    }
    if any(errors.values()):
        raise ValueError(f"Archived comparator decisions differ in validation: {errors}")
    return dict(
        validation_origins=len(rows),
        first_height=int(heights[0]),
        last_height=int(heights[-1]),
        offset_mismatches=errors,
    )


def run(storage, corpus_id):
    if str(corpus_id) == DATASET_ID:
        raise ValueError("Confirmation needs a new finalized Ethereum Corpus")
    lock = study.verify()
    seq = old_study.verify_lock()
    ref = research_study.verified()
    dest = study.OUT / "prospective" / str(corpus_id)
    if dest.exists():
        raise FileExistsError(f"Confirmation already exists at {dest}")
    corpus = open_corpus_dataset(storage, corpus_id)
    manifest_path = corpus.data_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    checksum = study.sha(corpus.data_path)
    if (
        str(corpus.dataset_id) != str(corpus_id)
        or corpus.chain_id != 1
        or manifest["output"]["sha256"] != checksum
        or manifest["finalized_anchor"]["tag"] != "finalized"
    ):
        raise ValueError("Independent Corpus identity, finality or checksum mismatch")
    source = load_corpus_blocks(storage, corpus_id)
    blocks = source.to_polars().to_pandas()
    if (
        len(blocks) != int(manifest["row_count"])
        or np.any(np.diff(blocks.block_number.to_numpy()) != 1)
        or np.any(np.diff(blocks.timestamp.to_numpy()) <= 0)
    ):
        raise ValueError("Corpus row count, continuity or chronological order mismatch")
    rows = old_study.prospective_rows(blocks)
    if int(manifest["finalized_anchor"]["block_number"]) < int(
        blocks.block_number.iloc[rows[-1] + 5]
    ):
        raise ValueError("Finalized anchor predates the last outcome")
    x, b = frozen_state(blocks, np.arange(rows[0], rows[-1] + 5), lock["config"]["state"])
    prices = np.lib.stride_tricks.sliding_window_view(b, 5)
    actual = blocks.base_fee_per_gas.to_numpy()[rows[:, None] + np.arange(1, 6)]
    np.testing.assert_array_equal(prices, actual)
    with (study.OUT / lock["policy_file"]).open("rb") as stream:
        policy = pickle.load(stream)
    heights, when = (blocks[col].to_numpy()[rows] for col in ("block_number", "timestamp"))
    winner = lock["winner"]
    offsets = {winner: backward.replay(policy, x, b, np.arange(len(rows)))}
    del x
    offsets.update(archived_offsets(blocks, rows, source, seq, ref))
    cuts = np.quantile(
        np.load(data.CACHE / "training/b.npy", mmap_mode="r")[:-4], [0.25, 0.50, 0.75]
    )
    tables = evaluate(prices, when, offsets, cuts, candidate=winner)
    tables["family"] = family_intervals(prices, when, offsets, winner)
    decisions = pd.DataFrame(dict(parent_height=heights, timestamp_utc_s=when, **offsets))
    for j in range(5):
        decisions[f"base_plus_{j + 1}_wei"] = prices[:, j]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "complete"
        staging.mkdir()
        for name, table in tables.items():
            table.to_csv(staging / f"{name}.csv", index=False)
        decisions.to_parquet(staging / "decisions.parquet", index=False)
        study.atomic_json(
            staging / "confirmation.json",
            dict(
                utc=study.now(),
                corpus_id=str(corpus_id),
                corpus_sha256=checksum,
                manifest_sha256=study.sha(manifest_path),
                freeze_sha256=study.sha(study.OUT / "freeze.json"),
                first_height=int(heights[0]),
                last_height=int(heights[-1]),
                n=len(rows),
                first_utc_s=int(when[0]),
                last_utc_s=int(when[-1]),
                family=4,
                bootstrap=dict(
                    primary_span_days=1,
                    sensitivity_span_days=3,
                    draws=5000,
                    seed=2026,
                    familywise_confidence=0.95,
                    individual_adjusted_confidence=0.9875,
                ),
                sha256={p.name: study.sha(p) for p in staging.iterdir()},
            ),
        )
        staging.rename(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", required=True, type=Path)
    parser.add_argument("--corpus-id", required=True, type=UUID)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(run(args.corpus_root, args.corpus_id))
