"""Independently replay M4 decisions using the raw archived predictor coordinates."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..end_to_end import bellman
from ..timing_confirmation import freeze
from . import features, replay, solver


def run():
    models = features.load_models()
    lock = freeze.read(freeze.MANIFEST)
    start = lock["parent_windows_inclusive"]["testing"][0]
    out = Path("outputs/control_exp/full_control")
    report = {}
    m, tips = bellman.parameters(4)
    pi = bellman.read_config(bellman.PILOT / "phase7_3/critical_candidate_models.json")["models"][
        "priority_log"
    ]
    for split in ["validation", "test"]:
        origins, _, blocks = replay.load_cohort(split)
        parents = origins[:, None] + np.arange(5)
        fees = blocks.loc[parents.ravel(), "next_base_wei"].to_numpy().reshape(-1, 5)
        report[split] = {}
        for arm, model in models.items():
            name = f"outputs/control_exp/predictive_error/testing/{arm}.npy"
            freeze.verify({name: lock["reference_only_sha256"][name]})
            signals = np.load(name, mmap_mode="r")[parents - start, :2]
            original = []
            for k in model["kernels"]:
                part = k["partition"]
                assert part["kind"] == "quantile" and part["n3"] == 1
                np.testing.assert_array_equal(part["mapping"], np.arange(256))
                original.append(dict(k, cuts1=part["cuts1"], cuts2=part["cuts2"]))
            native = bellman.seq_scores(
                fees, signals, dict(model, kernels=original), tips, m, pi, False
            )
            ids = [f"state_{i}" for i in range(1, 6)]
            bids = [f"q_{i}" for i in range(1, 6)]
            exported = pd.read_parquet(
                out / split / "origins.parquet",
                columns=["origin", "price_band", *ids, *bids],
                filters=[("policy", "==", arm), ("evaluator", "==", "history")],
            )
            exported = exported.set_index("origin").sort_index()
            np.testing.assert_array_equal(exported.index, origins)
            np.testing.assert_array_equal(bellman.choose_paths(native, tips), exported[bids])
            adapter, active = solver.scores(
                model,
                exported.price_band.to_numpy().astype(int) - 1,
                exported[ids].to_numpy(dtype=int),
                fees,
                4,
            )
            np.testing.assert_array_equal(active, tips)
            np.testing.assert_array_equal(adapter, native)
            report[split][arm] = dict(
                origins=len(origins),
                compared_bids=int(exported[bids].size),
                compared_values=int(native.size),
                maximum_value_gap_wei=float(abs(adapter - native).max()),
                changed_paths=0,
            )
    return report
