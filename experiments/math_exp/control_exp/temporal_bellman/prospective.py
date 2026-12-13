"""Confirm the five pre-specified Bellmans against KAIROS on the finalized 2027 Corpus."""

import argparse
import json
import tempfile
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd

from ..continuation_bellman import prospective as fvi_prospective
from ..continuation_bellman import study as fvi_study
from ..distributional_bellman.study import END, START, prospective_rows
from ..paper_timing_cohort import DATASET_ID
from ..stopping_metrics import _draw_counts
from .evaluation import FEE_COLUMNS, score_matched

OUT = fvi_study.OUT.parent / "temporal_bellman"
FAMILY = (*fvi_prospective.OLD, "continuation", "temporal")


def family_intervals(fees, timestamps, offsets):
    """Bonferroni-adjusted bilateral 99% intervals; day is primary, three days secondary."""
    fees, timestamps = np.asarray(fees), np.asarray(timestamps)
    n = len(fees)
    if (
        set(offsets) != {"kairos", *FAMILY}
        or fees.shape != (n, 5)
        or fees.dtype.kind not in "ui"
        or timestamps.dtype.kind not in "ui"
        or timestamps.shape != (n,)
        or not n
        or fees.min() < 1
        or fees.max() > np.iinfo(np.int64).max
        or np.any(np.diff(timestamps.astype(np.int64)) <= 0)
    ):
        raise ValueError("Need five frozen Bellmans and KAIROS, matched integer fees and UTC times")
    days, ids, counts = np.unique(timestamps // 86400, return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(
        days, np.arange(int(START.timestamp()) // 86400, int(END.timestamp()) // 86400)
    )
    selected = {}
    for key, code in offsets.items():
        code = np.asarray(code)
        if code.shape != (n,) or code.dtype.kind not in "iu" or np.any((code < 1) | (code > 5)):
            raise ValueError(f"Invalid one-based offset for {key}")
        selected[key] = fees[np.arange(n), code.astype(np.int64) - 1].astype(np.int64)
    results = []
    tail = 0.05 / (2 * len(FAMILY))
    for span in (1, 3):
        draws = _draw_counts(len(days), span, 5000, 2026)
        for key in FAMILY:
            delta = selected[key] - selected["kairos"]
            totals = np.bincount(ids, weights=delta, minlength=len(days))
            samples = (draws @ totals) / (draws @ counts)
            lo, lo95, hi95, hi = np.quantile(samples, [tail, 0.025, 0.975, 1 - tail])
            results.append(
                dict(
                    candidate=key,
                    reference="kairos",
                    n=n,
                    span_days=span,
                    delta_wei=delta.mean(),
                    lower95=lo95,
                    upper95=hi95,
                    lower_simultaneous=lo,
                    upper_simultaneous=hi,
                    individual_adjusted_confidence=1 - 2 * tail,
                    family_size=len(FAMILY),
                    primary=span == 1,
                    superior_primary=(hi < 0) if span == 1 else None,
                )
            )
    return pd.DataFrame(results)


def eligible_rows(blocks, lag):
    """Include every prospective origin with the predecessor of its oldest observed block."""
    rows = prospective_rows(blocks)
    if rows[0] < lag:
        raise ValueError(f"Need {lag} prior headers, including the oldest interval predecessor")
    history = blocks.iloc[rows[0] - lag : rows[0] + 1]
    if np.any(np.diff(history.block_number) != 1) or np.any(np.diff(history.timestamp) <= 0):
        raise ValueError("Incomplete or disordered encoder history at the first prospective origin")
    return rows


def run(storage, corpus_id, reference_dir=None):
    """Regenerate the previous family if needed, then score the additional locked rule."""
    from kairos.corpus import load_corpus_blocks, open_corpus_dataset

    from .study import infer_frozen, verify

    if str(corpus_id) == DATASET_ID:
        raise ValueError("Confirmation needs an independent finalized Ethereum Corpus")
    dest = OUT / "prospective" / str(corpus_id)
    if dest.exists():
        raise FileExistsError(dest)
    lock = verify()
    legacy_lock = fvi_study.verify()
    corpus = open_corpus_dataset(storage, corpus_id)
    manifest_path = corpus.data_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    checksum = fvi_study.sha(corpus.data_path)
    if (
        str(corpus.dataset_id) != str(corpus_id)
        or corpus.chain_id != 1
        or checksum != manifest["output"]["sha256"]
        or manifest["finalized_anchor"]["tag"] != "finalized"
    ):
        raise ValueError("Independent Corpus identity, finality or checksum mismatch")
    blocks = load_corpus_blocks(storage, corpus_id).to_polars().to_pandas()
    rows = eligible_rows(blocks, lock["config"]["lag"])
    if len(blocks) != int(manifest["row_count"]) or int(
        manifest["finalized_anchor"]["block_number"]
    ) < int(blocks.block_number.iloc[rows[-1] + 5]):
        raise ValueError("Corpus row count or finalized anchor mismatch")
    source = (
        fvi_study.OUT / "prospective" / str(corpus_id) if reference_dir is None else reference_dir
    )
    if not source.exists() and reference_dir is None:
        fvi_prospective.run(storage, corpus_id)
    receipt = json.loads((source / "confirmation.json").read_text())
    path = source / "decisions.parquet"
    if (
        str(corpus_id) != receipt["corpus_id"]
        or checksum != receipt["corpus_sha256"]
        or fvi_study.sha(manifest_path) != receipt["manifest_sha256"]
        or fvi_study.sha(path) != receipt["sha256"][path.name]
        or fvi_study.sha(fvi_study.OUT / "freeze.json") != receipt["freeze_sha256"]
    ):
        raise ValueError("Previous confirmation receipt mismatch")
    fees = blocks.base_fee_per_gas.to_numpy()[rows[:, None] + np.arange(1, 6)]
    frame = pd.read_parquet(path).rename(columns={legacy_lock["winner"]: "continuation"})
    np.testing.assert_array_equal(frame.parent_height, blocks.block_number.to_numpy()[rows])
    np.testing.assert_array_equal(frame.timestamp_utc_s, blocks.timestamp.to_numpy()[rows])
    np.testing.assert_array_equal(frame[FEE_COLUMNS].to_numpy(), fees)
    temporal, _ = infer_frozen(blocks, rows)
    np.testing.assert_array_equal(temporal.parent_height, frame.parent_height)
    frame["temporal"] = temporal.offset.to_numpy()
    full = 2 * blocks.gas_used.to_numpy()[rows] / blocks.gas_limit.to_numpy()[rows]
    frame["parent_fullness"] = full
    tables = score_matched(
        frame,
        full,
        price_cuts=lock["price_cuts"],
        fullness_cuts=lock["fullness_cuts"],
        tail_cuts=lock["tail_cuts"],
    )
    tables["family"] = family_intervals(
        fees, frame.timestamp_utc_s, {key: frame[key] for key in ("kairos", *FAMILY)}
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "complete"
        stage.mkdir()
        frame.to_parquet(stage / "decisions.parquet", index=False)
        for label, table in tables.items():
            table.to_csv(stage / f"{label}.csv", index=False)
        fvi_study.atomic_json(
            stage / "confirmation.json",
            dict(
                utc=fvi_study.now(),
                corpus_id=str(corpus_id),
                corpus_sha256=checksum,
                manifest_sha256=fvi_study.sha(manifest_path),
                old_confirmation_sha256=fvi_study.sha(source / "confirmation.json"),
                temporal_freeze_sha256=fvi_study.sha(OUT / "freeze.json"),
                family=list(FAMILY),
                comparator="kairos",
                n=len(rows),
                draws=5000,
                seed=2026,
                primary_span_days=1,
                secondary_span_days=3,
                familywise_confidence=0.95,
                adjusted_individual_confidence=0.99,
                first_height=int(frame.parent_height.iloc[0]),
                last_height=int(frame.parent_height.iloc[-1]),
                sha256={p.name: fvi_study.sha(p) for p in stage.iterdir()},
            ),
        )
        stage.rename(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", required=True, type=Path)
    parser.add_argument("--corpus-id", required=True, type=UUID)
    parser.add_argument("--reference-dir", type=Path)
    args = parser.parse_args()
    print(run(args.corpus_root, args.corpus_id, args.reference_dir))
