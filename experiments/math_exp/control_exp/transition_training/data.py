"""Frozen historical dependencies, separate observation tapes and kernel projections."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..distributional_bellman.research_kernel import encode
from ..end_to_end import bellman as b
from ..full_control import features as F
from ..timing_confirmation import freeze as f
from . import parity, transition

HERE = Path(__file__).resolve().parent
CFG = f.read(HERE / "config.json")
CONTROL = Path("outputs/control_exp")
HISTORY = CONTROL / "e2e_validation/histories"


def check_inputs():
    hashes = CFG["frozen_inputs"].copy()
    f.verify(hashes)
    frozen = f.read(parity.ARCHIVE / "manifest.json")
    files = {**frozen["inputs"], **frozen["outputs"]}
    for suffix in (
        "end_to_end/cohort/blocks.parquet",
        "end_to_end/cohort/episodes.parquet",
        "end_to_end/execution/configuration.json",
        "end_to_end/execution/hazard_surface.parquet",
        "e2e_validation/survival/selection.json",
        "e2e_validation/survival/surface.parquet",
        "phase7_5/configuration.json",
        "phase7_3/critical_kernel_metadata.json",
        "phase7_3/critical_candidate_models.json",
        "end_to_end/bellman.py",
        "full_control/solver.py",
        "full_control/replay.py",
        "full_control/features.py",
        "e2e_validation/economics.py",
        "e2e_validation/survival.py",
        "full_control/validation/origins.parquet",
        "full_control/test/origins.parquet",
        "predictive_error/validation/activity.pt",
        "timing_confirmation/activity.pkl.gz",
        "distributional_bellman/combination_64_price.pkl",
        "docs/math_dev/manifest_conferma_timing.json",
    ):
        (key,) = [k for k in files if k.endswith(suffix)]
        hashes[key] = files[key]
    hashes[str(HISTORY / "landmarks.parquet")] = f.read(HISTORY / "manifest.json")["sha256"]
    f.verify(hashes)
    lock = f.read(f.MANIFEST)
    checkpoint = torch.load(f.VAL / "activity.pt", map_location="cpu", weights_only=True)
    contract = dict(epoch=checkpoint["epoch"], **checkpoint["contract"])
    assert contract == lock["tcn_checkpoints"]["activity"] and checkpoint["epoch"] == 18
    pilot = pd.read_csv(b.PILOT / "phase7_1/transitions.csv")
    last = int(pilot.loc[pilot.role == "train", "target_height"].max())
    assert lock["parent_windows_inclusive"]["training"][1] + 5 < last
    for intervals in CFG["split"].values():
        for start, end in intervals:
            if start - 19 <= last or end < start:
                raise ValueError("Overlapping context/target windows")
            last = end + 5
    return hashes


def origins_for(split):
    return np.concatenate([np.arange(a, b + 1) for a, b in CFG["split"][split]])


def forecast(blocks, h):
    tape = (
        blocks.loc[h[0] - 19 : h[-1] + 5].reset_index()[list(F.COLUMNS)].rename(columns=F.COLUMNS)
    )
    np.testing.assert_array_equal(tape.block_number, np.arange(h[0] - 19, h[-1] + 6))

    def predict(t):
        seq, static = F.design(t, 19, len(t) - 1)
        p = F.predict_encoder(
            seq, static, np.arange(19, len(t)), f.VAL / "activity.pt", device="cpu"
        ).astype(float)
        return p / p.sum(axis=1, keepdims=True)

    p = predict(tape)
    for i in [0, len(p) // 2, len(p) - 1]:
        np.testing.assert_allclose(
            predict(tape.iloc[i : i + 20].reset_index(drop=True))[0], p[i], rtol=0, atol=1e-6
        )
    return p


@dataclass
class Panel:
    h: np.ndarray
    fees: np.ndarray
    weights: np.ndarray
    prob: np.ndarray
    label: np.ndarray
    base: np.ndarray
    slope: np.ndarray
    unsupported: np.ndarray


def prepare(split, models, blocks, tips, penalty, curve):
    h = origins_for(split)
    model = models["activity"]
    bands, states, fees = F.candidate_states(blocks, h, models)
    ids = states["activity"]
    pos = h[:, None] - h[0] + np.arange(5)
    p = forecast(blocks, h)
    projected = F.signals(p, F.encoder_fit()["library"]["means"])
    gas = blocks.loc[h[0] + 1 : h[-1] + 5, "gas_used"].to_numpy()
    limit = blocks.loc[h[0] + 1 : h[-1] + 5, "gas_limit"].to_numpy()
    marks = np.searchsorted(np.arange(1, 32) / 16, 2 * (gas / limit), side="right")
    missing = np.empty_like(ids, dtype=bool)
    for band, k in enumerate(model["kernels"]):
        sel = bands == band
        if not sel.any():
            continue
        np.testing.assert_array_equal(np.floor(32 * k["used"] / k["limit"]), np.arange(32))
        grid = encode(projected, k["partition"])
        ix = pos[sel]
        np.testing.assert_array_equal(grid[ix], ids[sel])
        missing[sel] = k["prob"][ids[sel], marks[ix], grid[ix + 1]] == 0
    base, slope, prior = transition.basis(model, bands, ids, fees, tips, penalty, curve)
    archive = parity.archived(h, "test" if split == "test" else "validation")
    np.testing.assert_array_equal(b.choose_paths(base, tips), archive)
    assert np.isfinite(slope).all() and p.shape[1] == 64
    return Panel(h, fees, p[pos], prior, (marks[pos] >= 16).astype(float), base, slope, missing)


def history_table(env, h, tips, steps=5):
    """First submission at a, current slot j, current q, no age reset on raises."""
    hazards = np.zeros((len(h), steps, steps, len(tips)))
    for j in range(steps):
        for a in range(j + 1):
            hazards[:, j, a], _ = env._predict(h[:, None] + a, j - a + 1, tips, 0, True, False)
    return hazards
