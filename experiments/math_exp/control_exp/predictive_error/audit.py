"""Reproduce the two sequential freezes and the released rolling cascade, on paper data only."""

import json
import pickle

import numpy as np
import pandas as pd
import polars as pl
import torch

from kairos.corpus import BlockFrame

from ..distributional_bellman import combination, research_data, research_kernel, study
from ..distributional_bellman.capacity import OUTPUT, ROOT
from ..distributional_bellman.research_data import RESULTS
from ..distributional_bellman.research_study import store_json
from ..paper_ml_paths import fee_paths
from ..paper_timing_cohort import cohort_audit, load_paper_blocks, paper_origins
from ..paper_timing_ml import digest

DEST = OUTPUT.parent / "predictive_error"
LOCK = RESULTS / "selection.json"


def frozen(path):
    expected = json.loads(LOCK.read_text())["sha256"]
    if digest(path) != expected[str(path.relative_to(ROOT))]:
        raise ValueError(f"Freeze mismatch: {path}")
    with path.open("rb") as f:
        return pickle.load(f)


def archive(role):
    name = f"decisions_{role}.parquet"
    manifest = json.loads((RESULTS / f"replay_{role}.json").read_text())
    assert digest(LOCK) == manifest["selection_sha256"]
    assert digest(RESULTS / name) == manifest["sha256"][name]
    return pd.read_parquet(RESULTS / name)


def main():
    torch.set_num_threads(2)
    DEST.mkdir(parents=True, exist_ok=True)
    blocks = load_paper_blocks(ROOT)
    cohort_audit(blocks).to_csv(DEST / "cohort.csv", index=False)
    assert (np.diff(blocks.timestamp.to_numpy()) > 0).all()
    source = BlockFrame(pl.from_pandas(blocks), 1)
    model = frozen(RESULTS / "winner.pkl")
    old = frozen(OUTPUT / "combination_64_price.pkl")
    frozen(OUTPUT / "fit_64.pkl")
    fit = research_data.encoder_fit()
    assert model["spec"]["n1"] == 64 and fit["loc"].numel() == 74
    assert len(old["kernels"][0]["cuts1"]) == 31
    for role in ("validation", "testing"):
        rows = paper_origins(blocks, role)
        df = archive(role)
        heights = blocks.block_number.to_numpy()[rows]
        stamps = blocks.timestamp.to_numpy()[rows]
        fees = fee_paths(blocks, rows)
        idx = np.arange(rows[0], rows[-1] + 5)
        np.testing.assert_array_equal(
            combination.immediate(blocks, idx), blocks.base_fee_per_gas.to_numpy()[idx + 1]
        )
        np.testing.assert_array_equal(heights, df.parent_height)
        np.testing.assert_array_equal(stamps, df.timestamp_utc_s)
        np.testing.assert_array_equal(fees, df.filter(regex="^base_plus_").to_numpy())
        x = research_data.features(blocks, idx[:-1], fit)
        new = research_kernel.replay_model(blocks, rows, x, model)
        first = combination.run(blocks, rows, x[:, :2], old)
        print(role, "sequential replay done, starting rolling", flush=True)
        rolling = study.benchmark(source, heights)
        checks = dict(
            n=len(rows),
            gaps_gt12=int((np.diff(stamps) > 12).sum()),
            archived_sha256=digest(RESULTS / f"decisions_{role}.parquet"),
            checkpoint=digest(OUTPUT / "fit_64.pkl"),
            freeze=digest(LOCK),
            price_cuts=model["price_cuts"].tolist(),
        )
        for name, offsets in (
            ("winner", new.offset),
            ("previous", first.offset),
            ("kairos", rolling),
        ):
            checks[name + "_different"] = int(np.count_nonzero(offsets != df[name]))
            checks[name + "_cost"] = fees[np.arange(len(rows)), np.asarray(offsets) - 1].mean()
        for name, values in (
            ("expected_wei", new.expected_wei),
            ("previous_expected_wei", first.expected_wei),
            ("root_margin_wei", new.root_margin_wei),
        ):
            checks[name + "_max_abs"] = float(
                np.max(np.abs(np.asarray(values) - df[name].to_numpy()))
            )
        print(role, checks, flush=True)
        store_json(DEST / f"audit_{role}.json", checks)
        assert not any(v for k, v in checks.items() if k.endswith("_different"))
        assert max(v for k, v in checks.items() if k.endswith("_max_abs")) < 2e-5
        np.save(DEST / f"rolling_{role}.npy", rolling)


if __name__ == "__main__":
    main()
