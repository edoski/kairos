"""One fixed temporal challenger, with and without the ordered activity profiles."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..distributional_bellman.capacity import ROOT, peak_rss_bytes
from ..distributional_bellman.research_data import features
from ..distributional_bellman.research_study import store_json
from ..paper_ml_features import future_fullness
from ..paper_ml_prototypes import inputs
from ..paper_timing_cohort import load_paper_blocks, paper_origins
from ..paper_timing_ml import digest
from ..temporal_bellman.data import folds, prefix_codebook
from ..temporal_bellman.encoders import fit_encoder, predict_encoder
from . import moments
from .audit import DEST

SPLITS = ("fold1", "fold2", "development", "validation", "testing")
ARMS = ("tcn", "activity")
PROTOCOL = Path(__file__).with_name("protocol.md")


def split(blocks, name):
    if name in SPLITS[:3]:
        return folds(blocks)[name]
    if name not in SPLITS:
        raise ValueError(name)
    return paper_origins(blocks, "training"), paper_origins(blocks, name)


def design(blocks, start, end):
    rows = np.arange(start, end + 1)
    part = blocks.iloc[start - 19 : end + 1]
    seq = np.column_stack(
        [2 * (part.gas_used / part.gas_limit)]
        + [
            np.log1p(part[col].to_numpy(dtype=float))
            for col in (
                "tx_count",
                "effective_priority_fee_per_gas_p50",
                "effective_priority_fee_per_gas_p90",
            )
        ]
    ).astype("f4")
    static = np.zeros((len(seq), 74), dtype="f4")
    for first in range(0, len(rows), 16384):
        batch = rows[first : first + 16384]
        static[first + 19 : first + 19 + len(batch)] = inputs(blocks, batch)
    np.testing.assert_array_equal(static[19:, 0], seq[19:, 0])
    np.testing.assert_array_equal(static[19:, [4, 6, 7]], seq[19:, 1:])
    for lag in range(1, 20):
        np.testing.assert_array_equal(static[19:, 14 + lag], seq[19 - lag : -lag, 0])
    return seq, static


def signals(sequence, static, rows, path, means):
    projection = np.column_stack((means[:, 0], means[:, 1:].mean(1)))
    out = np.empty((len(rows), 2))
    for i in range(0, len(rows), 65536):
        batch = rows[i : i + 65536]
        p = predict_encoder(sequence, static, batch, path, device="cpu").astype(float)
        p /= p.sum(1, keepdims=True)
        out[i : i + len(p)] = p @ projection
    return out


def run(blocks, name):
    train, rows = split(blocks, name)
    dest = DEST / name
    dest.mkdir(parents=True, exist_ok=True)
    full = DEST / ("validation" if name == "testing" else name)
    if name == "testing":
        selected = json.loads((DEST / "selection.json").read_text())
        for file, sha in selected["sha256"].items():
            assert digest(ROOT / file) == sha
    assert train[-1] + 5 < rows[0] - 19 and rows[0] - train[-1] >= 201
    assert blocks.timestamp.iloc[train[-1] + 5] < blocks.timestamp.iloc[rows[0] - 19]
    fit, labels = prefix_codebook(blocks, train)
    lib = fit["library"]
    starts = train[0] - 19
    seq, static = design(blocks, train[0], rows[-1] + 3)
    tr, ev = train - starts, rows - starts
    # Appending later headers cannot change the inputs at the first evaluated decision.
    first = rows[0]
    short = design(blocks.iloc[: first + 1], first, first)
    np.testing.assert_array_equal(short[0], seq[ev[0] - 19 : ev[0] + 1])
    np.testing.assert_allclose(short[1][-1], static[ev[0]], atol=1e-6)
    y = future_fullness(blocks, rows)
    for j in range(4):
        np.testing.assert_array_equal(
            y[:, j].astype("f4"),
            (2 * (blocks.gas_used / blocks.gas_limit)).to_numpy()[rows + j + 1].astype("f4"),
        )
    info = dict(
        fold=name,
        n_train=len(train),
        n_eval=len(rows),
        gap=rows[0] - train[-1] - 1,
        protocol=digest(PROTOCOL),
        train_last=int(blocks.block_number.iloc[train[-1]]),
        first=int(blocks.block_number.iloc[first]),
        last=int(blocks.block_number.iloc[rows[-1]]),
    )
    for key, i in [
        ("fit_last_target", train[-1] + 5),
        ("oldest_input", first - 19),
        ("parent", first),
        ("last_parent", rows[-1]),
    ] + [(f"plus{j}", first + j) for j in range(1, 6)]:
        info[key + "_utc"] = str(pd.Timestamp(blocks.timestamp.iloc[i], unit="s", tz="UTC"))
    x, z = static[tr[0] : tr[-1] + 1], static[ev[0] : ev[-1] + 1]
    info.update(moments.support(x, z))
    print(name, info, flush=True)
    noise = moments.estimate(x, lib["paths"], z)
    np.savez(dest / "moments.npz", **{k: np.stack(v) for k, v in noise.items()})
    del noise
    if name != "testing":
        np.save(dest / "base_train.npy", features(blocks, np.r_[train, train[-1] + 1], fit))
    np.save(dest / "base.npy", features(blocks, np.arange(first, rows[-1] + 4), fit))
    for arm in ARMS:
        checkpoint = full / f"{arm}.pt"
        channels = seq.copy()
        if arm == "tcn":
            channels[:, 1:] = 0
        if name != "testing":
            fit_encoder(
                channels,
                static,
                tr,
                lib["paths"],
                labels,
                lib["variogram"],
                checkpoint,
                arch="tcn",
                loss="original",
                device="cpu",
            )
            tx = signals(channels, static, np.r_[tr, tr[-1] + 1], checkpoint, lib["means"])
            np.save(dest / f"{arm}_train.npy", tx)
        vx = signals(channels, static, np.arange(ev[0], ev[-1] + 4), checkpoint, lib["means"])
        np.testing.assert_allclose(
            vx[:1],
            signals(channels[: ev[0] + 1], static[: ev[0] + 1], ev[:1], checkpoint, lib["means"]),
            rtol=1e-6,
        )
        np.save(dest / f"{arm}.npy", vx)
        info[arm + "_sha256"] = digest(checkpoint)
    info["peak_rss_bytes"] = peak_rss_bytes()
    info["sha256"] = {p.name: digest(p) for p in [dest / "moments.npz", *dest.glob("*.npy")]}
    store_json(dest / "inputs.json", info)
    print("ready", name, info["peak_rss_bytes"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=SPLITS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    DEST.mkdir(parents=True, exist_ok=True)
    moments.synthetic().to_csv(DEST / "synthetic.csv", index=False)
    blocks = load_paper_blocks(ROOT)
    assert np.all(np.diff(blocks.timestamp) > 0) and np.all(np.diff(blocks.block_number) == 1)
    for name in args.names:
        run(blocks, name)


if __name__ == "__main__":
    main()
