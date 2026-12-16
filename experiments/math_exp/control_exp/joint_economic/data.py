"""Causal inputs for joint fee control on the local, retrospective July cohort."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..distributional_bellman.combination import immediate
from ..distributional_bellman.research_data import encoder_fit
from ..end_to_end import bellman, cohort
from ..full_control import features
from ..paper_timing_ml import digest
from ..predictive_error.train import design
from ..temporal_bellman import encoders
from ..temporal_bellman.kernel import signals
from ..timing_confirmation import freeze as f

OUT = f.OUT.parent / "joint_economic/data"
COHORT = bellman.OUTPUT / "cohort"
CHECKPOINT = f.VAL / "activity.pt"
REFERENCE = f.OUT.parent / "full_control/manifest.json"
REFERENCE_SHA = "d8c358800fadd32f44a6c95350ee27a38ef809f138a3ad39d70a40cc296e3ad8"
BOUNDARY = int(pd.Timestamp("2026-07-20 06:00", tz="UTC").timestamp() * 1000)
COUNTS = {"train": 85_447, "validation": 1_188, "test": 11_928}


def _checkpoint():
    lock = f.read(f.MANIFEST)
    if digest(CHECKPOINT) != lock["input_sha256"][str(CHECKPOINT.relative_to(f.ROOT))]:
        raise ValueError("Changed activity checkpoint")
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if dict(epoch=ck["epoch"], **ck["contract"]) != lock["tcn_checkpoints"]["activity"]:
        raise ValueError("Unexpected TCN training contract")
    return ck


def encoder():
    """Fresh copy for D. Do not advance the policy RNG when loading the TCN."""
    ck = _checkpoint()
    with torch.random.fork_rng(devices=[]):
        model = encoders.TemporalEncoder(**ck["config"])
    model.load_state_dict(ck["model"])
    return model


def continuous(model, history, static):
    """Differentiable weights, with no discrete projections or future-state replication."""
    x, z = torch.as_tensor(history), torch.as_tensor(static)
    if x.shape[-2:] != (20, 4) or z.shape != (*x.shape[:-2], 74):
        raise ValueError("Expected aligned 20-by-4 windows and 74 static features")
    logits = model(x.reshape(-1, 20, 4), z.reshape(-1, 74))[:, :64]
    return logits.softmax(-1).reshape(*z.shape[:-1], 64)


def blocks():
    return pd.read_parquet(COHORT / "blocks.parquet")


def _splits(frame):
    episodes = pd.read_parquet(COHORT / "episodes.parquet")
    pd.testing.assert_frame_equal(cohort.eligible_origins(frame).reset_index(drop=True), episodes)
    indexed = frame.set_index("parent_height", verify_integrity=True)
    h = episodes.loc[episodes.split == "test", "parent_height"].to_numpy()
    # Reserve July 19 for the pilot and history selection. Purge both sides of 06:00.
    parts = {
        "train": episodes.loc[episodes.split == "train", "parent_height"].to_numpy(),
        "validation": h[indexed.loc[h + 5, "cutoff_ms"].to_numpy() < BOUNDARY],
        "test": h[indexed.loc[h - 20, "cutoff_ms"].to_numpy() >= BOUNDARY],
    }
    previous = 0
    for split, rows in parts.items():
        if len(rows) != COUNTS[split] or rows[0] - 20 <= previous or np.any(np.diff(rows) <= 0):
            raise ValueError(f"{split}: changed or overlapping inputs and targets")
        for step in (-20, 5):
            np.testing.assert_array_equal(indexed.loc[rows + step, "day"], indexed.loc[rows, "day"])
        previous = rows[-1] + 5
    return parts


def _normalized(tape, stats):
    seq, static = design(tape, 19, len(tape) - 1)
    values = encoders._values(seq, static, np.arange(19, len(seq)), 20)
    history, current, _ = encoders._standardize(values, stats, 20, "cpu")
    return history, current


def _audit_pilot():
    """Recover M, log-priority normalization and bid quantiles from pilot training alone."""
    pilot = bellman.PILOT
    state = pd.read_csv(pilot / "phase7_1/states.csv").query("role == 'train'")
    paid = (state.base_wei + state.p50_wei).dropna()
    if state.height.max() >= bellman.FIRST_VALIDATION:
        raise ValueError("Pilot M uses post-fit prices")
    for sigma in (3, 4, 5):
        np.testing.assert_allclose(
            paid.mean() + sigma * paid.std(), bellman.parameters(sigma)[0], atol=1e-5, rtol=0
        )
    trans = pd.read_csv(pilot / "phase7_1/transitions.csv").query("role == 'train'")
    targets = set(f.read(pilot / "phase3_labels_full.json")["verified"])
    eligible = trans[trans.target_height.isin(targets)].set_index("height")
    tips, last = [], 0
    by_height = eligible.next_base_wei.to_dict()
    with gzip.open(pilot / "phase3_pilot/inclusion.jsonl.gz", "rb") as stream:
        for line in stream:
            row = json.loads(line)
            h = row["parent_height"]
            if (
                h in by_height
                and row["tx_type"] == 2
                and row["gas"] == bellman.L
                and row["fee_cap"] >= by_height[h] + row["tip_cap"]
            ):
                tips.append(row["tip_cap"])
                last = max(last, h + 1)
    log = f.read(pilot / "phase7_3/critical_candidate_models.json")
    meta = f.read(pilot / "phase7_3/critical_kernel_metadata.json")
    if last >= bellman.FIRST_VALIDATION or len(tips) != log["training_rows"]:
        raise ValueError("Wrong pilot inclusion training range or count")
    curve = log["models"]["priority_log"]
    x = np.log1p(tips)
    np.testing.assert_allclose([x.mean(), x.std()], [*curve["center"], *curve["scale"]])
    positive = np.asarray(tips)[np.asarray(tips) > 0]
    np.testing.assert_allclose(np.quantile(positive, [0.5, 0.9]), meta["priority_quantiles"])
    return dict(
        paid_prices=len(paid),
        last_price=int(state.height.max()),
        inclusion_rows=len(tips),
        last_child=last,
        tip_quantiles=meta["priority_quantiles"],
    )


@torch.no_grad()
def _write_split(frame, split, h, net, stats, frozen, means, archive):
    # Discard everything except BlockFrame columns before constructing any TCN input.
    rows = frame[frame.parent_height.between(h[0] - 19, h[-1] + 5)]
    tape = (
        rows.iloc[:-1][list(features.COLUMNS)]
        .rename(columns=features.COLUMNS)
        .reset_index(drop=True)
    )
    np.testing.assert_array_equal(tape.block_number, np.arange(h[0] - 19, h[-1] + 5))
    np.testing.assert_array_equal(rows.cutoff_ms, 1000 * (rows.timestamp + 1))
    history, static = _normalized(tape, stats)
    weights = torch.cat(
        [
            continuous(net, x, z)
            for x, z in zip(history.split(4096), static.split(4096), strict=True)
        ]
    )
    p = weights.numpy().astype(float)
    projection = signals(p / p.sum(1, keepdims=True), means)
    saved = archive[tape.block_number.to_numpy()[19:] - f.PAPER_WINDOWS["testing"][0], :2]
    np.testing.assert_allclose(projection, saved, atol=1e-6, rtol=0)
    prices = immediate(tape, np.arange(19, len(tape)))
    np.testing.assert_array_equal(prices, rows.base_wei.to_numpy()[20:])
    at = h[:, None] - h[0] + np.arange(5)
    fees = prices[at].astype(np.int64)
    bands = np.searchsorted(frozen["price_cuts"], fees[:, 0])
    models = {"activity": frozen}
    states = features._states({"activity": projection}, at, bands, models)["activity"]
    original = features._states({"activity": saved}, at, bands, models)["activity"]
    np.testing.assert_array_equal(states, original)
    # Physically truncate the tape at all five cutoffs of three origins.
    error = 0.0
    for i in at[[0, len(h) // 2, -1]].ravel():
        x, z = _normalized(tape.iloc[i : i + 20].reset_index(drop=True), stats)
        expected = continuous(net, x, z)[0]
        torch.testing.assert_close(expected, weights[i], atol=1e-6, rtol=0)
        error = max(error, float((expected - weights[i]).abs().max()))
    output = OUT / split
    output.mkdir(parents=True, exist_ok=True)
    current = rows.iloc[at[:, 0] + 19]
    columns = dict(
        origins=h,
        day=current.day.to_numpy(dtype="U10"),
        cutoff_ms=current.cutoff_ms.to_numpy(),
        bands=bands,
        states=states,
        fees=fees,
        gas=rows.gas_used.to_numpy()[at + 20],
    )
    for key, arr in columns.items():
        np.save(output / key, arr)
    # Materialize overlapping contexts in chunks, then mmap on demand in training.
    for key, arr in (("history", history), ("static", static), ("weights", weights)):
        dest = np.lib.format.open_memmap(
            output / f"{key}.npy", mode="w+", dtype="f4", shape=(*at.shape, *arr.shape[1:])
        )
        for i in range(0, len(at), 2048):
            dest[i : i + 2048] = arr.numpy()[at[i : i + 2048]]
        del dest
    return dict(
        n=len(h),
        first=int(h[0]),
        last=int(h[-1]),
        oldest_rolling=int(h[0] - 20),
        last_label=int(h[-1] + 5),
        by_day=current.day.value_counts().sort_index().to_dict(),
        prefix_checks=15,
        prefix_weight_max_abs=error,
        projection_max_abs=float(abs(projection - saved).max()),
        states_equal=int(at.size),
    )


def prepare():
    """Build once, verify immutable inputs and products on resume."""
    manifest = OUT / "manifest.json"
    if manifest.exists():
        receipt = f.read(manifest)
        f.verify(receipt["inputs"])
        f.verify(receipt["products"])
        return receipt
    if digest(REFERENCE) != REFERENCE_SHA:
        raise ValueError("Changed historical control reference")
    refs = f.read(REFERENCE)["inputs"]
    selected = {
        k: v
        for k, v in refs.items()
        if k.startswith(
            (
                "outputs/control_exp/end_to_end/cohort/",
                "outputs/control_exp/mempool_pilot/",
                "outputs/control_exp/e2e_validation/survival/selection.json",
                "outputs/control_exp/e2e_validation/survival/surface.parquet",
            )
        )
    }
    f.verify(selected)
    lock = f.read(f.MANIFEST)
    archived = f.TEST / "activity.npy"
    key = str(archived.relative_to(f.ROOT))
    f.verify({key: lock["reference_only_sha256"][key]})
    frozen = features.load_models()["activity"]
    fit, ck = encoder_fit(), _checkpoint()
    n = lock["mlp"]["training_n"]
    if (
        fit["centers"].shape != (64, 4)
        or sum(k["counts"].sum() for k in frozen["kernels"]) != n
        or ck["epoch"] != 18
        or frozen["spec"] != lock["kernel"]["spec"]
    ):
        raise ValueError("Unexpected codebook, kernel fit or TCN")
    frame = blocks()
    net = encoder().eval()
    archive = np.load(archived, mmap_mode="r")
    files = [
        Path(__file__),
        REFERENCE,
        f.MANIFEST,
        CHECKPOINT,
        f.OUT / "activity.pkl.gz",
        archived,
        f.OUTPUT / "fit_64.pkl",
        f.OUTPUT / "combination_64_price.pkl",
        *(
            bellman.PILOT / path
            for path in (
                "phase7_1/states.csv",
                "phase7_1/transitions.csv",
                "phase3_labels_full.json",
                "phase3_pilot/inclusion.jsonl.gz",
            )
        ),
    ]
    receipt = dict(
        inputs=selected | f.sha(files),
        train_n=n,
        timing_windows=lock["parent_windows_inclusive"],
        price_cuts=lock["kernel"]["price_cuts_wei"],
        history=f.read(f.OUT.parent / "e2e_validation/survival/selection.json")["roles"],
        pilot=_audit_pilot(),
        boundary_ms=BOUNDARY,
        split={},
    )
    for name, h in _splits(frame).items():
        receipt["split"][name] = _write_split(
            frame, name, h, net, ck["stats"], frozen, fit["library"]["means"], archive
        )
    receipt["products"] = f.sha(sorted(OUT.glob("*/*.npy")))
    temp = manifest.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt, indent=2) + "\n")
    temp.replace(manifest)
    return receipt


def load(split, days=13, stride=1):
    """Return chronological mmap views. The stride is anchored at the final train origin."""
    if split not in COUNTS or days not in range(1, 14) or stride < 1:
        raise ValueError("Unexpected split, training days or stride")
    if split != "train" and (days != 13 or stride != 1):
        raise ValueError("Validation and test are fixed")
    if not (OUT / "manifest.json").exists():
        prepare()
    arrays = {p.stem: np.load(p, mmap_mode="c") for p in (OUT / split).glob("*.npy")}
    if split == "train":
        start = np.searchsorted(arrays["day"], f"2026-07-{19 - days:02d}")
        first = start + (len(arrays["day"]) - 1 - start) % stride
        arrays = {key: value[first::stride] for key, value in arrays.items()}
    return arrays


if __name__ == "__main__":
    print(json.dumps(prepare()["split"], indent=2))
