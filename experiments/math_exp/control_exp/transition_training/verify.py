"""Reconcile evidence without retraining or reading the raw corpus."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..full_control import analysis
from ..full_control.study import sha
from ..timing_confirmation import freeze as f
from .data import CFG, origins_for
from .parity import ARCHIVE


def verify(out):
    manifest = f.read(out / "manifest.json")
    f.verify(manifest["inputs"])
    f.verify(manifest["source"])
    for filename, digest in manifest["outputs"].items():
        if sha(out / filename) != digest:
            raise ValueError(f"Output changed: {filename}")
    assert manifest["config"] == sha(out / "config.json")
    table = pd.read_csv(out / "epochs.csv")
    grads = pd.read_csv(out / "gradients.csv")
    assert (grads.grad_norm > 0).all() and (grads.step_norm > 0).all()
    for name, e in manifest["selected"].items():
        rows = table.loc[table.policy == name]
        assert rows.loc[rows.j.idxmin(), "epoch"] == e
        assert rows.epoch.max() == min(e + CFG["patience"], CFG["epochs"])
        assert manifest["gate"]["checkpoints"][name + ".pt"] == sha(out / (name + ".pt"))
    requested = [f"requested_{j}" for j in range(1, 6)]
    columns = [
        "origin",
        "policy",
        "scenario",
        "inclusion",
        "paid",
        "objective",
        "mass_steps",
        *requested,
        *analysis.Q,
    ]
    for split, folder in [("validation", out / "validation"), ("test", out)]:
        frame = pd.read_parquet(folder / "origins.parquet", columns=columns)
        summary = pd.read_csv(folder / "summary.csv").set_index(["scenario", "policy"])
        h = origins_for(split)
        assert not frame.duplicated(["scenario", "policy", "origin"]).any()
        assert len(frame) == len(h) * len(summary)
        for key, part in frame.groupby(["scenario", "policy"]):
            np.testing.assert_array_equal(part.origin, h)
            q = part[requested].to_numpy()
            assert np.all(np.diff(q, axis=1) >= 0)
            assert np.isin(q, [-1, *manifest["tips_wei"]]).all()
            visible = q.copy()
            if key[0] == "delay_1":
                visible[:, 1:] = np.where(q[:, :-1] >= 0, q[:, :-1], q[:, 1:])
            np.testing.assert_array_equal(visible, part[analysis.Q])
            np.testing.assert_allclose(
                part.objective,
                part.paid + (1 - part.inclusion) * manifest["penalty_wei"] / 1e9,
                rtol=0,
                atol=1e-13,
            )
            item = summary.loc[key]
            np.testing.assert_allclose(
                [
                    item.fee_origin_gwei,
                    item.fee_included_gwei,
                    item.inclusion_pct,
                    item.wait_blocks,
                ],
                [
                    part.paid.mean(),
                    part.paid.sum() / part.inclusion.sum(),
                    part.inclusion.mean() * 100,
                    part.mass_steps.sum() / part.inclusion.sum(),
                ],
                rtol=0,
                atol=1e-12,
            )
        support = pd.read_csv(folder / "bid_support.csv")
        sums = support.groupby(["scenario", "policy"]).outside_per_origin.sum()
        np.testing.assert_allclose(
            sums, summary.loc[sums.index, "unsupported_attempt_mass"], rtol=0, atol=1e-12
        )
        for period in ("days", "blocks"):
            counts = pd.read_csv(folder / f"paired_{period}.csv").groupby(
                ["scenario", "policy", "reference"]
            )
            for key, rows in counts:
                assert rows.n.sum() == len(h)
                left, right = [
                    frame[(frame.scenario == key[0]) & (frame.policy == p)][analysis.Q].to_numpy()
                    for p in key[1:]
                ]
                assert rows.visible_paths_changed.sum() == (left != right).any(axis=1).sum()
                assert rows.visible_slots_changed.sum() == (left != right).sum()
        original = pd.read_parquet(
            ARCHIVE / split / "origins.parquet",
            filters=[("policy", "==", "activity"), ("evaluator", "==", "history")],
            columns=["origin", *analysis.VARS],
        ).set_index("origin")
        actual = frame[(frame.scenario == "instant") & (frame.policy == "empirical")]
        np.testing.assert_allclose(
            actual[analysis.VARS], original.loc[h, analysis.VARS], rtol=0, atol=1e-13
        )
        print(split, len(h), len(summary), "verified", flush=True)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
