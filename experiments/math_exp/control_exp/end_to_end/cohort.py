"""Intersezione del Corpus Ethereum canonico con gli snapshot storici Flashbots verificati."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.mempool_audit import sha256
from experiments.math_exp.control_exp.paper_timing_cohort import (
    DATASET_ID,
    DATASET_SHA256,
    PAPER_WINDOWS,
    load_paper_blocks,
)
from kairos.temporal import _forming_child_base_fee

DAYS = tuple(f"2026-07-{day:02d}" for day in range(6, 22))
VALIDATION_DAY = "2026-07-19"
TEST_START = "2026-07-20"
VALIDATION_HEIGHT = 25_568_240
HORIZON = 5


def eligible_origins(blocks):
    """Cinque decisioni dopo il warmup e cinque blocchi osservati nello stesso giorno UTC."""
    h = blocks.parent_height
    if not h.is_monotonic_increasing or not h.is_unique:
        raise ValueError("Duplicati o ordine non canonico")
    timed = h.between(*PAPER_WINDOWS["testing"])
    same_day = blocks.day.eq(blocks.day.shift(-HORIZON))
    consecutive = h.shift(-HORIZON).eq(h + HORIZON)
    eligible = timed & same_day & consecutive
    for step in range(HORIZON):
        eligible &= blocks.warmup_complete.shift(-step, fill_value=False)
    frozen_fit = blocks.day.ne(VALIDATION_DAY) | h.ge(VALIDATION_HEIGHT)
    return blocks.loc[eligible & frozen_fit, ["parent_height", "day", "split", "paper_iloc"]].copy()


def build(root):
    folder = root / "outputs/control_exp"
    destination = folder / "end_to_end/cohort"
    destination.mkdir(parents=True, exist_ok=True)
    corpus = load_paper_blocks(root)
    heights = corpus.block_number.to_numpy()
    inventory = pd.read_csv(folder / "phase7_6/extended/inventory.csv").set_index("day")
    if tuple(inventory.index) != DAYS:
        raise ValueError("Inventario mempool diverso dalle 16 date di sviluppo congelate")
    cut = json.loads((folder / "mempool_pilot/2026-07-19/phase7_1/penalty.json").read_text())
    proofs, pieces = [], []
    for day in DAYS:
        pilot = day == VALIDATION_DAY
        directory = folder / ("mempool_pilot" if pilot else "phase7_6/days") / day
        metadata = directory / ("phase3_pilot/report.json" if pilot else "extension_complete.json")
        state_file = directory / ("phase3_pilot/market.jsonl.gz" if pilot else "states.jsonl.gz")
        archive = directory / f"{day}.csv.zip"
        manifest = json.loads(metadata.read_text())
        info = manifest if pilot else manifest["plan"]
        state_sha = sha256(state_file)
        archive_sha = sha256(archive)
        if (
            info["blocks"]
            != {"dataset_id": DATASET_ID, "dataset_sha256": DATASET_SHA256, "chain_id": 1}
            or archive_sha != inventory.loc[day, "archive_sha256"]
            or archive_sha != info["zip_sha256" if pilot else "archive_sha256"]
            or (not pilot and state_sha != manifest["sha256"]["states.jsonl.gz"])
        ):
            raise ValueError(f"Provenienza incoerente {day}")
        with gzip.open(state_file, "rt") as stream:
            states = pd.DataFrame.from_records(map(json.loads, stream))
        midnight = int(pd.Timestamp(day, tz="UTC").timestamp())
        first, stop = np.searchsorted(corpus.timestamp.to_numpy(), [midnight, midnight + 86400])
        block = (
            corpus.iloc[first:stop]
            .rename(
                columns={
                    "block_number": "parent_height",
                    "base_fee_per_gas": "base_wei",
                    "effective_priority_fee_per_gas_p50": "all_tx_gas_weighted_p50_wei",
                    "effective_priority_fee_per_gas_p90": "all_tx_gas_weighted_p90_wei",
                }
            )
            .copy()
        )
        if not np.all(np.diff(heights[first - 20 : stop + 5]) == 1):
            raise ValueError(f"Storia o esiti non consecutivi {day}")
        block["day"] = day
        block["split"] = (
            "train" if day < VALIDATION_DAY else ("validation" if day < TEST_START else "test")
        )
        block["paper_iloc"] = np.arange(first, stop)
        block["x"] = 2 * block.gas_used / block.gas_limit
        block["next_base_wei"] = [
            _forming_child_base_fee(int(b), int(g), int(lim))
            for b, g, lim in zip(block.base_wei, block.gas_used, block.gas_limit, strict=True)
        ]
        if not np.array_equal(
            block.next_base_wei, corpus.base_fee_per_gas.iloc[first + 1 : stop + 1]
        ):
            raise ValueError(f"Base fee del figlio non riconciliata {day}")
        block["cutoff_ms"] = block.timestamp * 1000 + 1000
        expected_warm = block.cutoff_ms >= (midnight + 7200) * 1000
        # Nell'ultima riga del giorno il Corpus custodisce h+5 ma manca lo snapshot mempool.
        observed = block.iloc[:-1]
        if not (
            np.array_equal(observed.parent_height, states.parent_height)
            and np.array_equal(observed.cutoff_ms, states.cutoff_ms)
            and np.array_equal(observed.next_base_wei, states.next_base_fee_wei)
            and np.array_equal(observed.base_wei, states.parent_base_fee_wei)
            and np.allclose(observed.x, states.parent_x, rtol=0, atol=1e-14)
            and np.array_equal(expected_warm.iloc[:-1], states.warmup_complete)
            and len(states) == inventory.loc[day, "states"]
        ):
            raise ValueError(f"Snapshot non riconciliati con il Corpus {day}")
        block["snapshot_available"] = block.parent_height.isin(states.parent_height)
        block["warmup_complete"] = expected_warm & block.snapshot_available
        if (
            pilot
            and int(block.loc[block.parent_height == VALIDATION_HEIGHT, "cutoff_ms"].item())
            != cut["boundary_ms"]
        ):
            raise ValueError("Confine del fit storico non riprodotto")
        pieces.append(block)
        proofs.append(
            dict(
                day=day,
                archive_sha256=archive_sha,
                state_sha256=state_sha,
                manifest_sha256=sha256(metadata),
                states=len(states),
                blocks=len(block),
            )
        )
    blocks = pd.concat(pieces, ignore_index=True)
    episodes = eligible_origins(blocks)
    counts = pd.DataFrame(proofs)
    counts["warm_snapshots"] = counts.day.map(blocks.groupby("day").warmup_complete.sum())
    counts["origins"] = counts.day.map(episodes.groupby("day").size())
    counts["split"] = counts.day.map(blocks.groupby("day").split.first())
    blocks.to_parquet(destination / "blocks.parquet", index=False)
    episodes.to_parquet(destination / "episodes.parquet", index=False)
    counts.to_csv(destination / "coverage.csv", index=False)
    summary = dict(
        paper_dataset_id=DATASET_ID,
        paper_sha256=DATASET_SHA256,
        paper_test_origins=PAPER_WINDOWS["testing"][1] - PAPER_WINDOWS["testing"][0] + 1,
        validation_first_height=VALIDATION_HEIGHT,
        validation_first_cutoff_ms=cut["boundary_ms"],
        days=DAYS,
        created_split="6–18 train, 19 validation only after original fit, 20–21 retrospective test",
        horizon=HORIZON,
        latency_ms=1000,
        warmup_ms=7_200_000,
        episodes_sha256=sha256(destination / "episodes.parquet"),
        canonical_blocks_sha256=sha256(destination / "blocks.parquet"),
        coverage_sha256=sha256(destination / "coverage.csv"),
    )
    (destination / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return counts


def attach_priority(folder):
    """Aggiunge una sola riga di quantili causali per parent, preservando la geometria."""
    blocks = pd.read_parquet(folder / "blocks.parquet")
    tips = pd.read_parquet(folder / "priority.parquet")
    required = {"p50_wei", "p25_wei", "p75_wei", "p50_source_height", "tip_sample_n"}
    if not required.issubset(tips) or tips.p50_source_height.gt(tips.parent_height).any():
        raise ValueError("Percentili assenti o successivi alla decisione")
    if not np.array_equal(blocks.parent_height, tips.parent_height):
        raise ValueError("Universi o ordine diversi tra blocchi e priority")
    for col in tips:
        if col in blocks:
            if not tips[col].equals(blocks[col]):
                raise ValueError(f"Colonna condivisa incoerente {col}")
        else:
            blocks[col] = tips[col]
    out = folder / "blocks.tmp.parquet"
    blocks.to_parquet(out, index=False)
    out.replace(folder / "blocks.parquet")
    manifest_file = folder / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    manifest.update(
        priority_sha256=sha256(folder / "priority.parquet"),
        blocks_with_priority_sha256=sha256(folder / "blocks.parquet"),
    )
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--attach-priority", action="store_true")
    args = parser.parse_args()
    if args.attach_priority:
        attach_priority(args.root / "outputs/control_exp/end_to_end/cohort")
    else:
        print(
            build(args.root)
            .groupby("split")[["blocks", "states", "warm_snapshots", "origins"]]
            .sum()
        )
