"""Verify the frozen inputs and replay the unchanged rolling comparator on the scored rows."""

import argparse
import json
import time

import numpy as np
import polars as pl
import torch

from kairos.corpus import BlockFrame

from ..distributional_bellman.capacity import ROOT, peak_rss_bytes
from ..distributional_bellman.study import benchmark
from ..paper_ml_paths import fee_paths
from ..paper_timing_cohort import paper_origins
from ..paper_timing_ml import digest
from ..predictive_error.audit import archive
from ..predictive_error.reduce import Days
from .data import get_blocks

OUT = ROOT / "outputs/control_exp/epoch_history"


def audit(role):
    start = time.monotonic()
    if role == "testing" and not (OUT / "selection.json").exists():
        raise ValueError("Lock validation selection first")
    freeze_path = ROOT / "docs/math_dev/manifest_conferma_timing.json"
    freeze = json.loads(freeze_path.read_bytes())
    hashes = {**freeze["source_sha256"], **freeze["input_sha256"]}
    if role == "testing":
        hashes.update(freeze["reference_only_sha256"])
    for path, expected in hashes.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Frozen file changed: {path}")
    blocks = get_blocks(role)
    rows = paper_origins(blocks, role)
    ref = archive(role)
    fees = fee_paths(blocks, rows)
    heights = blocks.block_number.to_numpy()[rows]
    ts = blocks.timestamp.to_numpy()[rows]
    np.testing.assert_array_equal(heights, ref.parent_height)
    np.testing.assert_array_equal(ts, ref.timestamp_utc_s)
    np.testing.assert_array_equal(fees, ref.filter(regex="^base_plus_").to_numpy())
    torch.set_num_threads(2)
    support = blocks.iloc[rows[0] - 20 : rows[-1] + 4]
    rolling = benchmark(BlockFrame(pl.from_pandas(support), 1), heights)
    np.testing.assert_array_equal(rolling, ref.kairos)
    np.testing.assert_array_equal(
        rolling, np.load(OUT.parent / "predictive_error" / f"rolling_{role}.npy")
    )
    index = np.arange(len(rows))
    # winner and previous used the same MLP and donor means in the refinement freeze.
    difference = fees[index, ref.winner - 1] - fees[index, ref.previous - 1]
    days = Days(ts)
    delta, lo, hi = days.interval(difference)
    result = dict(
        role=role,
        n=len(rows),
        days=len(days.days),
        heights=[int(heights[0]), int(heights[-1])],
        checked_sha256=len(hashes),
        freeze_sha256=digest(freeze_path),
        matched_heights_timestamps_and_five_fees=len(rows),
        native_rolling_offset_mismatches=int((rolling != ref.kairos).sum()),
        native_rolling_total_wei=int(fees[index, rolling - 1].sum()),
        historical_mlp_grid_64x4_minus_32x4=dict(
            changed_offsets=int((ref.winner != ref.previous).sum()),
            delta=float(delta),
            lo=float(lo),
            hi=float(hi),
        ),
        elapsed_s=time.monotonic() - start,
        peak_rss_bytes=peak_rss_bytes(),
    )
    (OUT / f"audit_{role}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["validation", "testing"])
    audit(parser.parse_args().role)
