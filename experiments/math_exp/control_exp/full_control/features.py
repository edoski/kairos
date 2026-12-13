"""Frozen historical encoders for full control at the five successive closed parents."""

import gzip
import json
import pickle

import numpy as np
import pandas as pd
import torch

from kairos.min_block_fee import decode_action

from ..distributional_bellman.capacity import predict
from ..distributional_bellman.combination import immediate
from ..distributional_bellman.research_data import encoder_fit
from ..distributional_bellman.research_kernel import encode
from ..paper_kairos_inference import _released_model
from ..paper_timing_metrics import rolling_offsets
from ..paper_timing_ml import digest
from ..predictive_error.audit import frozen
from ..predictive_error.train import design
from ..temporal_bellman.encoders import predict_encoder
from ..temporal_bellman.kernel import signals
from ..timing_confirmation import freeze as f
from ..timing_confirmation.prospective.confirm import PARENT_SHA
from ..timing_confirmation.replay import contexts

ARMS = ("activity", "base")
COLUMNS = {
    "parent_height": "block_number",
    "timestamp": "timestamp",
    "base_wei": "base_fee_per_gas",
    "gas_used": "gas_used",
    "gas_limit": "gas_limit",
    "tx_count": "tx_count",
    "all_tx_gas_weighted_p50_wei": "effective_priority_fee_per_gas_p50",
    "all_tx_gas_weighted_p90_wei": "effective_priority_fee_per_gas_p90",
}


def load_models():
    """Load both frozen marked kernels after checking their complete inference dependencies."""
    lock = f.read(f.MANIFEST)
    if digest(f.MANIFEST) != PARENT_SHA or lock["runtime"] != f.versions():
        raise ValueError("Frozen historical manifest or runtime differs")
    paths = (
        f.LOCK,
        f.WINNER,
        f.OUTPUT / "selection.json",
        f.OUTPUT / "combination_64_price.pkl",
        f.OUTPUT / "fit_64.pkl",
        f.OUTPUT / "fit_64.json",
        f.VAL / "activity.pt",
        f.OUT / "activity.pkl.gz",
    )
    keys = [str(p.relative_to(f.ROOT)) for p in paths]
    f.verify({key: lock["input_sha256"][key] for key in keys})
    f.verify(lock["source_sha256"])
    torch.set_num_threads(lock["torch_threads"])
    with gzip.open(f.OUT / "activity.pkl.gz", "rb") as stream:
        models = {"activity": pickle.load(stream), "base": frozen(f.WINNER)}
    for arm, model in models.items():
        np.testing.assert_array_equal(model["price_cuts"], lock["kernel"]["price_cuts_wei"])
        if model["spec"] != models["activity"]["spec"]:
            raise ValueError(f"{arm}: different frozen kernel specification")
    return models


def _signals_at(tape, first, last, fit):
    rows = np.arange(first, last + 1)
    seq, static = design(tape, first, last)
    p = predict_encoder(seq, static, rows - first + 19, f.VAL / "activity.pt", device="cpu")
    p = p.astype(np.float64)
    means = fit["library"]["means"]
    return {
        "activity": signals(p / p.sum(axis=1, keepdims=True), means),
        "base": signals(predict(tape, rows, fit), means),
    }


def _states(projections, positions, bands, models):
    result = {}
    for arm, model in models.items():
        states = np.empty(positions.shape, dtype=np.int16)
        for band, kernel in enumerate(model["kernels"]):
            select = bands == band
            if np.any(select):
                current = projections[arm][positions[select]].reshape(-1, 2)
                states[select] = encode(current, kernel["partition"]).reshape(-1, 5)
        result[arm] = states
    return result


def candidate_states(blocks, origins, models, *, audit=None):
    """Return original price bands, five renewed state IDs per arm and known next prices.

    The archive contains only projections from causal features. It is an independent
    check on inference and on quantization at the *original* price band after waiting.
    """
    origins = np.asarray(origins)
    if origins.ndim != 1 or not origins.size or origins.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty integer vector of closed parents")
    if len(np.unique(origins)) != len(origins) or set(models) != set(ARMS):
        raise ValueError("Duplicated origins or missing frozen model")
    if "parent_height" not in blocks.columns:
        blocks = blocks.reset_index()
    first, last = int(origins.min()), int(origins.max()) + 4
    visible = blocks.loc[blocks.parent_height.between(first - 19, last)]
    tape = visible[list(COLUMNS)].rename(columns=COLUMNS).reset_index(drop=True)
    heights = tape.block_number.to_numpy()
    np.testing.assert_array_equal(heights, np.arange(first - 19, last + 1))
    np.testing.assert_array_equal(visible.cutoff_ms, 1000 * (tape.timestamp.to_numpy() + 1))
    times = pd.to_datetime(tape.timestamp, unit="s", utc=True)
    if times.min() < pd.Timestamp("2026-07-19", tz="UTC") or times.max() >= pd.Timestamp(
        "2026-07-22", tz="UTC"
    ):
        raise ValueError("Only the authorized validation and test dates can be encoded")
    if tape.isna().any().any() or np.any(np.diff(tape.timestamp) <= 0):
        raise ValueError("Missing or unordered closed header")

    fit = encoder_fit()
    projections = _signals_at(tape, 19, len(tape) - 1, fit)
    positions = origins.astype("i8")[:, None] - first + np.arange(5)
    prices = immediate(tape, np.arange(19, len(tape)))
    np.testing.assert_array_equal(prices, visible.next_base_wei.to_numpy()[19:])
    bands = np.searchsorted(models["activity"]["price_cuts"], prices[positions[:, 0]])
    states = _states(projections, positions, bands, models)

    lock = f.read(f.MANIFEST)
    first_archived, last_archived = lock["parent_windows_inclusive"]["testing"]
    archive_rows = heights[19:] - first_archived
    if archive_rows.min() < 0 or heights[-1] > last_archived:
        raise ValueError("Cohort falls outside historical timing test")
    reference = {}
    errors = {}
    for arm in ARMS:
        path = f.TEST / f"{arm}.npy"
        key = str(path.relative_to(f.ROOT))
        f.verify({key: lock["reference_only_sha256"][key]})
        reference[arm] = np.load(path, mmap_mode="r")[archive_rows, :2]
        np.testing.assert_allclose(projections[arm], reference[arm], atol=1e-6, rtol=0)
        errors[arm] = float(np.max(np.abs(projections[arm] - reference[arm])))
    reference_states = _states(reference, positions, bands, models)
    for arm in ARMS:
        np.testing.assert_array_equal(states[arm], reference_states[arm])

    if audit is not None:
        # Fixed examples at both boundaries and the centre; truncate raw input at h+j.
        checked = []
        prefix_error = dict.fromkeys(ARMS, 0.0)
        for origin in np.unique(np.sort(origins)[[0, len(origins) // 2, -1]]):
            for j in range(5):
                pos = int(origin - first + j)
                end = pos + 19
                prefix = tape.iloc[pos : end + 1].reset_index(drop=True)
                short = _signals_at(prefix, 19, 19, fit)
                np.testing.assert_array_equal(
                    immediate(prefix, np.array([19])), prices[pos : pos + 1]
                )
                band = np.searchsorted(models["activity"]["price_cuts"], prices[origin - first])
                for arm in ARMS:
                    np.testing.assert_allclose(
                        short[arm][0], projections[arm][pos], rtol=0, atol=1e-6
                    )
                    observed = encode(short[arm], models[arm]["kernels"][band]["partition"]).item()
                    expected = states[arm][np.flatnonzero(origins == origin)[0], j]
                    if observed != expected:
                        raise ValueError(f"{origin}+{j}: different {arm} state on physical prefix")
                    error = float(np.max(np.abs(short[arm][0] - projections[arm][pos])))
                    prefix_error[arm] = max(prefix_error[arm], error)
                checked.append(
                    [int(origin), j, int(heights[end]), int(visible.cutoff_ms.iloc[end])]
                )
        audit.update(
            archive_signal_max_abs=errors,
            prefix_signal_max_abs=prefix_error,
            state_comparisons=int(positions.size * len(ARMS)),
            state_differences=0,
            prefix_trace=checked,
        )
    return bands, states, prices[positions]


@torch.inference_mode()
def _rolling_audit(blocks, episodes, folder):
    head_path = folder.parent.parent / "paper_timing/kairos_ethereum_actions.parquet"
    steps_path = folder.parent / "rolling_actions.parquet"
    for path, meta in (
        (head_path, head_path.with_suffix(".json")),
        (steps_path, folder.parent / "rolling/reproducibility.json"),
    ):
        if digest(path) != f.read(meta)["actions_sha256"]:
            raise ValueError(f"{path}: different archive of historical decisions")
    stored_heads = pd.read_parquet(head_path).set_index("parent_block", verify_integrity=True)
    stored_steps = pd.read_parquet(steps_path).set_index("origin", verify_integrity=True)
    lock = f.read(f.MANIFEST)
    key = str((f.ASSETS / "manifest.json").relative_to(f.ROOT))
    f.verify({key: lock["input_sha256"][key]})
    receipt = {}
    for day, group in episodes[episodes.split.isin(["validation", "test"])].groupby("day"):
        origins = group.parent_height.to_numpy()
        if day not in ("2026-07-19", "2026-07-20", "2026-07-21"):
            raise ValueError("Unexpected validation/replay day")
        first, last = origins[0], origins[-1]
        np.testing.assert_array_equal(origins, np.arange(first, last + 1))
        tape = blocks.loc[blocks.parent_height.between(first - 20, last + 3), list(COLUMNS)]
        tape = tape.rename(columns=COLUMNS).reset_index(drop=True)
        np.testing.assert_array_equal(tape.block_number, np.arange(first - 20, last + 4))
        x = contexts(tape)
        if x.shape != (len(origins) + 3, 20, 10):
            raise ValueError("Invalid KAIROS context with predecessor")
        votes = {}
        for k in (5, 4, 3, 2):
            model = _released_model(f.ASSETS, k, x.shape[-1])
            count = len(origins) + 5 - k
            actions = torch.cat(
                [decode_action(model(b.contiguous())) for b in x[:count].split(256)]
            )
            np.testing.assert_array_equal(
                actions, stored_heads.loc[np.arange(first, first + count), f"action_k{k}"]
            )
            votes[k] = actions.numpy() + 1
        steps = rolling_offsets(votes, np.arange(len(origins)))
        np.testing.assert_array_equal(steps, stored_steps.loc[origins, "submit_step"])
        np.testing.assert_array_equal(
            origins + steps - 1, stored_steps.loc[origins, "submit_parent"]
        )
        for i in [0, len(origins) // 2, len(origins) - 1]:
            for j in range(4):
                at = i + j
                torch.testing.assert_close(
                    contexts(tape.iloc[at : at + 21])[0], x[at], rtol=0, atol=0
                )
        receipt[day] = dict(
            n=len(origins),
            head_comparisons=sum(len(v) for v in votes.values()),
            context_prefix_comparisons=12,
            mismatches=0,
            slot_counts=np.bincount(steps, minlength=6)[1:].tolist(),
        )
    return receipt


def audit_inputs():
    """Rebuild the two complete feature tapes from the hash-locked common July cohort."""
    folder = f.ROOT / "outputs/control_exp/end_to_end/cohort"
    meta = f.read(folder / "manifest.json")
    actual = {
        "blocks.parquet": meta["blocks_with_priority_sha256"],
        "episodes.parquet": meta["episodes_sha256"],
    }
    for filename, expected in actual.items():
        if digest(folder / filename) != expected:
            raise ValueError(f"Different historical source {filename}")
    models = load_models()
    episodes = pd.read_parquet(folder / "episodes.parquet")
    blocks = pd.read_parquet(folder / "blocks.parquet")
    receipt = {}
    for split in ("validation", "test"):
        origins = episodes.loc[episodes.split == split, "parent_height"].to_numpy()
        receipt[split] = {"origins": len(origins)}
        candidate_states(blocks, origins, models, audit=receipt[split])
    receipt["kairos"] = _rolling_audit(blocks, episodes, folder)
    return receipt


if __name__ == "__main__":
    print(json.dumps(audit_inputs(), indent=2))
