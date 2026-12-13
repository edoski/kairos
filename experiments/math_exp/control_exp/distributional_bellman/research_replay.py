"""Replay only the locked candidate and the two fixed comparators on matched origins."""

import argparse
import json
import pickle
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
import polars as pl
import torch

from kairos.corpus import BlockFrame, load_corpus_blocks, open_corpus_dataset

from ..paper_ml_paths import fee_paths
from ..paper_timing_cohort import DATASET_ID, DATASET_SHA256, PAPER_WINDOWS, paper_origins
from ..paper_timing_ml import digest
from ..stopping_metrics import _draw_counts, _levels
from . import combination, sequential
from .capacity import OUTPUT, ROOT, peak_rss_bytes
from .research_data import RESULTS, development_blocks, encoder_fit, features
from .research_study import replay, store_json, verified
from .study import benchmark, paired, prospective_rows


def score(blocks, rows, train_blocks, frame, old, kairos, role, dest):
    fees = fee_paths(blocks, rows)
    heights = blocks.block_number.to_numpy()[rows]
    when = blocks.timestamp.to_numpy()[rows]
    np.testing.assert_array_equal(frame.parent_height, heights)
    np.testing.assert_array_equal(old.parent_height, heights)
    decisions = pd.DataFrame(
        dict(
            parent_height=heights,
            timestamp_utc_s=when,
            winner=frame.offset,
            previous=old.offset,
            kairos=kairos,
            expected_wei=frame.expected_wei,
            previous_expected_wei=old.expected_wei,
            root_margin_wei=frame.root_margin_wei,
            integer_fallbacks=frame.integer_fallbacks,
        )
    )
    for j in range(5):
        decisions[f"base_plus_{j + 1}_wei"] = fees[:, j]
    if role in PAPER_WINDOWS:
        archive = pd.read_parquet(OUTPUT / f"decisions_{role}.parquet")
        for col in (
            "parent_height",
            "timestamp_utc_s",
            "kairos",
            *(f"base_plus_{j}_wei" for j in range(1, 6)),
        ):
            np.testing.assert_array_equal(decisions[col], archive[col])
        np.testing.assert_array_equal(old.offset, archive.winner)
    train = paper_origins(train_blocks, "training")[::3]
    price_cuts = np.quantile(combination.immediate(train_blocks, train), [0.25, 0.5, 0.75])
    full_cuts = np.quantile(
        2 * (train_blocks.gas_used / train_blocks.gas_limit).to_numpy()[train], [1 / 3, 2 / 3]
    )
    choices = {
        ("winner", "bellman"): frame.offset,
        ("previous", "bellman"): old.offset,
        ("kairos", "rolling"): kairos,
    }
    exp = {("winner", "bellman"): frame.expected_wei, ("previous", "bellman"): old.expected_wei}
    full = 2 * (blocks.gas_used / blocks.gas_limit).to_numpy()[rows]
    summary, daily, prices = _levels(
        fees, when, 1 + np.searchsorted(price_cuts, fees[:, 0]), choices, exp
    )
    fullness = _levels(fees, when, 1 + np.searchsorted(full_cuts, full), choices, exp)[2]
    prices[["cut25_train", "cut50_train", "cut75_train"]] = price_cuts
    fullness[["cut1_train", "cut2_train"]] = full_cuts
    for table in (prices, fullness):
        for ref in ("kairos", "previous"):
            by_band = table.query("law==@ref").set_index("band").selected_wei
            table[f"delta_vs_{ref}_wei"] = table.selected_wei - table.band.map(by_band)
            table[f"contribution_vs_{ref}_wei"] = table[f"delta_vs_{ref}_wei"] * table.n / len(rows)
    _, day_id = np.unique(when // 86400, return_inverse=True)
    total_days = int(day_id.max()) + 1
    draws = _draw_counts(total_days, 1, 5000, 2026)
    regime_cis = []
    pos = np.arange(len(rows))
    for label, band in (
        ("price", 1 + np.searchsorted(price_cuts, fees[:, 0])),
        ("fullness", 1 + np.searchsorted(full_cuts, full)),
    ):
        for group in np.unique(band):
            mask = band == group
            days = day_id[mask]
            counts = np.bincount(days, minlength=total_days)
            sampled_n = draws @ counts
            keep = sampled_n > 0
            for reference in ("previous", "kairos"):
                diff = (
                    fees[pos, frame.offset.to_numpy() - 1]
                    - fees[pos, decisions[reference].to_numpy() - 1]
                )
                total = np.bincount(days, weights=diff[mask], minlength=total_days)
                lo, hi = np.quantile((draws[keep] @ total) / sampled_n[keep], [0.025, 0.975])
                regime_cis.append(
                    dict(
                        stratification=label,
                        band=group,
                        reference=reference,
                        n=int(mask.sum()),
                        days=int((counts > 0).sum()),
                        valid_draws=int(keep.sum()),
                        delta=diff[mask].mean(),
                        lower=lo,
                        upper=hi,
                    )
                )
    weeks = []
    for a, b in (("winner", "kairos"), ("winner", "previous"), ("previous", "kairos")):
        lhs = daily.query("law==@a").sort_values("date").set_index("date")
        rhs = daily.query("law==@b").sort_values("date").set_index("date")
        for i, week in lhs.groupby(np.arange(len(lhs)) // 7):
            weeks.append(
                dict(
                    candidate=a,
                    reference=b,
                    week=i + 1,
                    start=week.index[0],
                    end=week.index[-1],
                    n=week.n.sum(),
                    delta_wei=np.average(
                        week.selected_wei - rhs.loc[week.index, "selected_wei"], weights=week.n
                    ),
                )
            )
    dest.mkdir(exist_ok=True, parents=True)
    decisions.to_parquet(dest / f"decisions_{role}.parquet", index=False)
    for name, table in (
        ("scores", summary),
        ("daily", daily),
        ("paired", paired(daily)),
        ("price", prices),
        ("fullness", fullness),
        ("regime_intervals", pd.DataFrame(regime_cis)),
        ("weeks", pd.DataFrame(weeks)),
    ):
        table.to_csv(dest / f"{name}_{role}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["validation", "testing", "confirmation"])
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--corpus-id", type=UUID)
    args = parser.parse_args()
    role = args.role
    torch.set_num_threads(2)
    lock = verified()
    train_blocks = development_blocks()
    dest = RESULTS
    started = time.monotonic()
    if role == "confirmation":
        if not (args.corpus_root and args.corpus_id) or str(args.corpus_id) == DATASET_ID:
            parser.error("Provide the independent finalized Ethereum corpus")
        corpus = open_corpus_dataset(args.corpus_root, args.corpus_id)
        source = load_corpus_blocks(args.corpus_root, args.corpus_id)
        if source.chain_id != 1:
            raise ValueError("Expected Ethereum mainnet")
        blocks = source.to_polars().to_pandas()
        rows = prospective_rows(blocks)
        dest = RESULTS / "prospective" / str(args.corpus_id)
        corpus_id, sha = str(args.corpus_id), digest(corpus.data_path)
        manifest = json.loads((corpus.data_path.parent / "manifest.json").read_text())
        if sha != manifest["output"]["sha256"]:
            raise ValueError("Independent corpus digest mismatch")
    else:
        first, last = PAPER_WINDOWS[role]
        corpus = open_corpus_dataset(ROOT / "outputs/zenodo-22094893", UUID(DATASET_ID))
        sha = digest(corpus.data_path)
        if sha != DATASET_SHA256 or corpus.chain_id != 1:
            raise ValueError("Historical corpus identity")
        blocks = pd.read_parquet(
            corpus.data_path,
            filters=[("block_number", ">=", first - 20), ("block_number", "<=", last + 5)],
        )
        source = BlockFrame(pl.from_pandas(blocks), 1)
        rows = paper_origins(blocks, role)
        corpus_id = DATASET_ID
    marker = dest / f"replay_{role}.json"
    if marker.exists():
        raise FileExistsError(f"Completed replay already exists: {marker}")
    parents = np.arange(rows[0], rows[-1] + 4)
    check = np.arange(rows[0], rows[-1] + 5)
    np.testing.assert_array_equal(
        combination.immediate(blocks, check), blocks.base_fee_per_gas.to_numpy()[check + 1]
    )
    with (RESULTS / "winner.pkl").open("rb") as stream:
        model = pickle.load(stream)
    x = features(blocks, parents, encoder_fit(lock["encoder"]))
    winner = replay(blocks, rows, x, model, lock["spec"])
    if role == "validation":
        archived = pd.read_parquet(RESULTS / "winner_validation.parquet")
        np.testing.assert_array_equal(winner.offset, archived.offset)
    with (OUTPUT / "combination_64_price.pkl").open("rb") as stream:
        previous = pickle.load(stream)
    old = combination.run(
        blocks,
        rows,
        sequential.signals(blocks, parents, combination.load_encoder(previous)),
        previous,
    )
    kairos = benchmark(source, blocks.block_number.to_numpy()[rows])
    score(blocks, rows, train_blocks, winner, old, kairos, role, dest)
    store_json(
        marker,
        dict(
            role=role,
            n=len(rows),
            first_height=int(blocks.block_number.iloc[rows[0]]),
            last_height=int(blocks.block_number.iloc[rows[-1]]),
            corpus_id=corpus_id,
            data_sha256=sha,
            selection_sha256=digest(RESULTS / "selection.json"),
            utc=datetime.now(UTC).isoformat(),
            seconds=time.monotonic() - started,
            peak_rss_bytes=peak_rss_bytes(),
            sha256={
                p.name: digest(p)
                for p in sorted(dest.glob(f"*_{role}.*"))
                if p.suffix in (".parquet", ".csv")
            },
        ),
    )


if __name__ == "__main__":
    main()
