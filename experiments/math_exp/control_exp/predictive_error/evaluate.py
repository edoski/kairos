"""Replay Bellman and retain laws, margins, outcomes and support for a separate reduction."""

import argparse
import json

import numpy as np
import pandas as pd

from ..distributional_bellman.combination import immediate
from ..distributional_bellman.research_kernel import encode, fit_model, replay_model
from ..distributional_bellman.research_study import store_json
from ..paper_ml_features import future_fullness
from ..paper_ml_paths import fee_paths
from ..paper_timing_cohort import load_paper_blocks
from ..paper_timing_ml import digest
from ..temporal_bellman.kernel import replay as bellman
from .audit import DEST, RESULTS, ROOT, archive, frozen
from .train import ARMS, PROTOCOL, SPLITS, split

MODELS = ("base", "first", *ARMS)


def distribution(k):
    """E[|X_i-X_j|^0.5 | starting state] under the marked kernel, all six pairs."""
    p = k["prob"]
    transition = p.sum(axis=1)
    marks = 2 * (k["used"] / k["limit"])
    assert np.all(np.diff(marks) > 0) and len(marks) == 32
    distance = np.sqrt(np.abs(marks[:, None] - marks))
    laws = [p.sum(2)]
    for _ in range(3):
        laws.append(transition @ laws[-1])
    # After the first mark, the distribution at lag d is laws[d-1] in the child.
    joint = []
    for i, j in zip(*np.triu_indices(4, 1), strict=True):
        delta = np.einsum("imj,jm->i", p, laws[j - i - 1] @ distance)
        for _ in range(i):
            delta = transition @ delta
        joint.append(delta)
    np.testing.assert_allclose(np.sum(laws, axis=2), 1, atol=1e-12)
    return np.stack(laws, axis=1), np.tile(marks, (len(p), 1)), np.column_stack(joint)


def evidence(blocks, train, rows, tx, vx, model, y, fees, arm):
    replay, q = bellman(blocks, rows, vx[:, :2], model)
    np.testing.assert_array_equal(replay.parent_height, blocks.block_number.to_numpy()[rows])
    idx = np.arange(len(rows))
    group = np.searchsorted(model["price_cuts"], fees[:, 0])
    tg = np.searchsorted(model["price_cuts"], immediate(blocks, train))
    # Concatenate per-quartile tables, each row addressed by a single integer key.
    table, support = [], []
    state = np.full(len(rows), -1, dtype="i2")
    counts = np.zeros(len(rows), dtype="i4")
    margins = (q - fees[:, :4]) / fees[:, :4]
    high = np.zeros(len(rows), bool)
    start = 0
    for b, k in enumerate(model["kernels"]):
        table.append(distribution(k))
        sample = np.flatnonzero(group == b)
        part = k["partition"]
        s = encode(vx, part)
        source = s[sample]
        state[sample] = start + source
        start += len(k["counts"])
        mark = np.minimum((16 * y[sample, 0]).astype(int), 31)
        child = s[sample + 1]
        hits = k["prob"][source, mark, child] * k["counts"][source]
        counts[sample] = np.rint(hits).astype(int)
        np.testing.assert_allclose(hits, counts[sample], rtol=0, atol=1e-10)
        support.append(
            dict(
                arm=arm,
                band=b + 1,
                n=len(sample),
                zero=int((counts[sample] == 0).sum()),
                at_most_5=int((counts[sample] <= 5).sum()),
                **k["support"],
            )
        )
        if arm == "base":
            # The comparison groups are defined before observing evaluation activity.
            src = encode(tx[:-1][tg == b], part)
            cuts = pd.Series(tx[:-1, 3][tg == b]).groupby(src).median().to_numpy()
            high[sample] = vx[sample, 3] > cuts[source]
    assert (state >= 0).all()
    stop = replay.offset.to_numpy()
    np.testing.assert_array_equal(stop, replay_model(blocks, rows, vx, model).offset)
    np.testing.assert_allclose(margins[:, 0] * fees[:, 0], replay.root_margin_wei, atol=2e-5)
    laws, marks, vs = [np.concatenate(a) for a in zip(*table, strict=True)]
    assert np.all((stop >= 1) & (stop <= 5))
    result = dict(
        offset=stop.astype("i1"),
        state=state,
        law=laws,
        marks=marks,
        vs=vs,
        margin=margins,
        counts=counts,
    )
    if arm == "base":
        result.update(dispersion=vx[idx, 3], high=high)
    return {f"{arm}_{key}": v for key, v in result.items()}, support


def verify_reference(name, arm, offsets):
    if name in ("validation", "testing"):
        expected = archive(name)["winner" if arm == "base" else "previous"]
    elif name == "development":
        expected = np.load(
            RESULTS / "internal" / ("q64x4.npy" if arm == "base" else "frozen_refit.npy")
        )
    else:
        directory = (
            DEST.parent
            / "temporal_bellman/results"
            / name
            / ("mlp_g64" if arm == "base" else "mlp_g32")
        )
        expected = pd.read_parquet(directory / "actions.parquet").offset
    np.testing.assert_array_equal(offsets, expected)


def run(blocks, name):
    dest = DEST / name
    full = DEST / ("validation" if name == "testing" else name)
    train, rows = split(blocks, name)
    for d in {full, dest}:
        meta = json.loads((d / "inputs.json").read_text())
        assert meta["protocol"] == digest(PROTOCOL)
        for filename, sha in meta["sha256"].items():
            assert digest(d / filename) == sha
        for arm in ARMS:
            assert digest(full / f"{arm}.pt") == meta[arm + "_sha256"]
    y = future_fullness(blocks, rows)
    fees = fee_paths(blocks, rows)
    np.testing.assert_array_equal(fees[:, 0], immediate(blocks, rows))
    data = dict(
        parent=blocks.block_number.to_numpy()[rows],
        ts=blocks.timestamp.to_numpy()[rows],
        y=y,
        fees=fees,
        x=(2 * (blocks.gas_used / blocks.gas_limit)).to_numpy()[rows],
    )
    if name in ("validation", "testing"):
        data["kairos_offset"] = np.load(DEST / f"rolling_{name}.npy")
        np.testing.assert_array_equal(data["kairos_offset"], archive(name).kairos)
    support = []
    for arm in MODELS:
        encoder = "base" if arm == "first" else arm
        tx = np.load(full / f"{encoder}_train.npy", mmap_mode="r")
        vx = np.load(dest / f"{encoder}.npy", mmap_mode="r")
        model = fit_model(blocks, train, tx, {"n1": 32 if arm == "first" else 64})
        if arm == "base" and name in ("validation", "testing"):
            saved = frozen(RESULTS / "winner.pkl")
            for k, ref in zip(model["kernels"], saved["kernels"], strict=True):
                np.testing.assert_array_equal(k["prob"], ref["prob"])
        record, counts = evidence(blocks, train, rows, tx, vx, model, y, fees, arm)
        data.update(record)
        support.extend(counts)
        if arm in ("base", "first"):
            verify_reference(name, arm, data[f"{arm}_offset"])
        print(name, arm, "verified", len(rows), flush=True)
        del model
    pd.DataFrame(support).to_csv(dest / "support.csv", index=False)
    np.savez_compressed(dest / "evidence.npz", **data)
    store_json(
        dest / "check.json",
        dict(
            n=len(rows),
            verified=["base", "first"],
            evidence=digest(dest / "evidence.npz"),
            moments=digest(dest / "moments.npz"),
            support=digest(dest / "support.csv"),
        ),
    )


def select():
    path = DEST / "validation"
    with np.load(path / "evidence.npz") as data:
        fees = data["fees"]
        costs = {
            m: int(fees[np.arange(len(fees)), data[m + "_offset"] - 1].sum())
            for m in ("base", *ARMS)
        }
    nominated = min(ARMS, key=costs.get)
    selection = nominated if costs[nominated] < costs["base"] else "base"
    files = [
        PROTOCOL,
        path / "inputs.json",
        path / "evidence.npz",
        *(path / f"{m}.pt" for m in ARMS),
    ]
    lock = dict(
        role="validation",
        n=len(fees),
        total_wei=costs,
        nominated=nominated,
        selected=selection,
        sha256={str(p.relative_to(ROOT)): digest(p) for p in files},
    )
    target = DEST / "selection.json"
    if target.exists():
        assert json.loads(target.read_text()) == lock
    else:
        store_json(target, lock)
    print("validation selection:", selection, "nomination:", nominated, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=SPLITS)
    args = parser.parse_args()
    blocks = load_paper_blocks(ROOT)
    for name in args.names:
        if name == "testing":
            select()
        run(blocks, name)
        if name == "validation":
            select()


if __name__ == "__main__":
    main()
