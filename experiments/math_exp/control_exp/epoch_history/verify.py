"""Reproduce saved checkpoint decisions from individual closed-parent prefixes."""

import argparse
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kairos.temporal import _forming_child_base_fee

from ..distributional_bellman.sequential import integer_wait
from ..paper_ml_prototypes import inputs
from ..paper_timing_cohort import paper_origins
from ..paper_timing_ml import digest
from . import data, train


@torch.inference_mode()
def prefix_signal(prefix, model, state, means):
    """Exactly the twenty closed headers visible to a single live decision."""
    assert len(prefix) == 20
    x = torch.from_numpy(inputs(prefix, np.array([19])))
    stats = state["stats"]
    loc, scale = stats[-1]
    current = ((x - loc) / scale).clamp(-8, 8)
    if state["config"]["arch"] == "mlp":
        logits = model(current)
    else:
        market = np.column_stack(
            (
                2 * prefix.gas_used / prefix.gas_limit,
                np.log1p(prefix.tx_count.to_numpy(dtype=float)),
                np.log1p(prefix.effective_priority_fee_per_gas_p50.to_numpy(dtype=float)),
                np.log1p(prefix.effective_priority_fee_per_gas_p90.to_numpy(dtype=float)),
            )
        )
        loc, scale = stats[0]
        ordered = ((torch.from_numpy(market.astype("f4")) - loc) / scale).clamp(-8, 8)
        logits = model(ordered.unsqueeze(0), current)
    probs = logits[0, :64].softmax(0).numpy().astype("f8")
    probs /= probs.sum()
    return probs @ np.column_stack((means[:, 0], means[:, 1:].mean(1)))


def check_prefixes(blocks, rows, path, role):
    window, arch, seed, file = path.relative_to(train.OUT).parts
    state = torch.load(path, weights_only=True)
    network = train.make_model(arch).eval()
    network.load_state_dict(state["model"])
    means = np.load(train.OUT / "data" / window / "means.npy")
    folder = path.parent / f"{path.stem}_{role}"
    kp = path.parent / f"{path.stem}_validation/kernel.pkl.gz"
    kernel_hash = json.loads((kp.parent / "manifest.json").read_text())["files"][kp.name]
    if digest(kp) != kernel_hash:
        raise ValueError(f"Changed fitted kernel {kp}")
    with gzip.open(kp, "rb") as stream:
        fit = pickle.load(stream)
    tr = data.training_rows(blocks, window)
    assert tr[-1] + 5 < rows[0] - 19
    # The forming child's fee is known from the parent. Verify the four training price bands.
    fees = blocks.base_fee_per_gas.to_numpy()[tr + 1]
    np.testing.assert_array_equal(np.quantile(fees, [0.25, 0.5, 0.75]), fit["price_cuts"])
    assert sum(k["counts"].sum() for k in fit["kernels"]) == len(tr)
    chosen = rows[[0, len(rows) // 2, -4]]
    heights = blocks.block_number.to_numpy()
    obs = pd.read_parquet(
        folder / "decisions.parquet",
        filters=[("parent_height", "in", list(heights[(chosen[:, None] + np.arange(4)).ravel()]))],
    ).set_index("parent_height")
    measurements = []
    for row in chosen:
        record = obs.loc[heights[row]]
        band = np.searchsorted(fit["price_cuts"], record["fee_1"])
        assert band + 1 == record.price_band
        kernel = fit["kernels"][band]
        part = kernel["partition"]
        assert part["n2"] == 4 and len(part["cuts1"]) == 63
        target = kernel["limit"] // 2
        factor = 1 + (kernel["used"] - target) / (8 * target)
        vf = np.ones(256)
        waits = {}
        for remaining in range(2, 6):
            q = np.einsum("imj,m,j->i", kernel["prob"], factor, vf, optimize=False)
            waits[remaining] = q
            vf = np.minimum(1, q)
        max_signal_error, max_margin_error = 0.0, 0.0
        offset = 5
        for j in range(4):
            at = row + j
            prefix = blocks.iloc[at - 19 : at + 1]
            h = prefix.iloc[-1]
            price = _forming_child_base_fee(
                int(h.base_fee_per_gas), int(h.gas_used), int(h.gas_limit)
            )
            assert price == int(record[f"fee_{j + 1}"])
            s = prefix_signal(prefix, network, state, means)
            stored = obs.loc[heights[at], ["signal_first", "signal_tail"]].to_numpy(dtype=float)
            error = float(np.abs(s - stored).max())
            max_signal_error = max(max_signal_error, error)
            np.testing.assert_allclose(s, stored, rtol=0, atol=1e-6)
            # Always use the origin's price band, even if the price crosses a threshold later.
            i = np.searchsorted(part["cuts1"], s[0])
            cell = part["mapping"][4 * i + np.searchsorted(part["cuts2"][i], s[1])]
            if j == 0:
                assert record.kernel_cell == 256 * band + cell
            remaining = 5 - j
            wait = price * waits[remaining][cell]
            bound = sum(factor.max() ** k for k in range(remaining - 1)) + price * 1e-12
            if abs(wait - price) <= bound:
                wait = integer_wait(kernel)(remaining, price)[cell]
            margin = (wait - price) / price
            margin_error = float(abs(margin - record[f"margin_{j + 1}"]))
            assert margin_error < 1e-10, (window, arch, j, margin_error)
            max_margin_error = max(max_margin_error, margin_error)
            if offset == 5 and price <= wait + 16 * np.finfo(float).eps * max(price, wait):
                offset = j + 1
        assert offset == record.offset and int(record[f"fee_{offset}"]) == int(record.cost_wei)
        measurements.append(
            dict(
                parent=int(heights[row]),
                offset=offset,
                max_abs_signal_difference=max_signal_error,
                max_abs_relative_margin_difference=max_margin_error,
            )
        )
    return dict(
        checkpoint=str(path.relative_to(train.OUT)),
        checkpoint_sha256=digest(path),
        kernel_sha256=kernel_hash,
        role=role,
        train_n=len(tr),
        sample=measurements,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validation", "testing"])
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    blocks = data.get_blocks(args.stage)
    rows = paper_origins(blocks, args.stage)
    paths = sorted(p.resolve() for p in args.checkpoints)
    result = [check_prefixes(blocks, rows, p, args.stage) for p in paths]
    destination = train.OUT / f"verification_{args.stage}.json"
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(destination, flush=True)


if __name__ == "__main__":
    main()
