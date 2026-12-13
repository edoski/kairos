"""Refit the 64×4 training kernel and score its frozen stopping rule on paired origins."""

import argparse
import gzip
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..continuation_bellman.backward import stop_now
from ..distributional_bellman.capacity import ROOT, peak_rss_bytes
from ..distributional_bellman.research_kernel import encode
from ..paper_ml_features import future_fullness
from ..paper_ml_paths import fee_paths
from ..paper_timing_cohort import paper_origins
from ..paper_timing_ml import digest
from ..predictive_error.audit import DEST as FROZEN
from ..predictive_error.audit import archive
from ..predictive_error.evaluate import distribution
from ..predictive_error.reduce import Days, crps
from ..temporal_bellman.kernel import fit, replay

OUT = ROOT / "outputs/control_exp/epoch_history"
FEE = [f"fee_{j}" for j in range(1, 6)]
MARGIN = [f"margin_{j}" for j in range(1, 5)]


def role_outcomes(blocks, rows, role):
    ref = archive(role)
    parent = blocks.block_number.to_numpy()[rows]
    ts = blocks.timestamp.to_numpy()[rows]
    fees = fee_paths(blocks, rows)
    rolling = ref.kairos.to_numpy()
    np.testing.assert_array_equal(parent, ref.parent_height)
    np.testing.assert_array_equal(ts, ref.timestamp_utc_s)
    np.testing.assert_array_equal(fees, ref.filter(regex="^base_plus_").to_numpy())
    np.testing.assert_array_equal(rolling, np.load(FROZEN / f"rolling_{role}.npy"))
    if not (
        fees.dtype.kind in "iu" and np.all(fees > 0) and np.all((rolling >= 1) & (rolling <= 5))
    ):
        raise ValueError("Invalid integer fee path or archived rolling action")
    return pd.DataFrame(
        dict(
            parent_height=parent,
            timestamp=ts,
            rolling_offset=rolling,
            **dict(zip(FEE, fees.T, strict=True)),
        )
    )


def score(blocks, rows, vx, model, records, raw_mean):
    actions, q = replay(blocks, rows, vx, model)
    np.testing.assert_array_equal(actions.parent_height, records.parent_height)
    fees = records[FEE].to_numpy()
    y = future_fullness(blocks, rows)
    offset = actions.offset.to_numpy()
    bands = np.searchsorted(model["price_cuts"], fees[:, 0])
    state = np.empty(len(rows), dtype=np.int16)
    squared = np.empty_like(y, dtype=float)
    scores = np.empty_like(squared)
    for band, kernel in enumerate(model["kernels"]):
        take = bands == band
        if not take.any():
            continue
        s = encode(vx[: len(rows)][take], kernel["partition"])
        # The state ID is the quartile and the rank of the occupied 2D quantile cell.
        if len(kernel["counts"]) != 64 * 4:
            raise ValueError("Empty quantile cell: ordinal state IDs are not comparable")
        state[take] = band * 256 + s
        laws, marks, _ = distribution(kernel)
        mean = np.einsum("ihm,im->ih", laws, marks)
        squared[take] = np.square(mean[s] - y[take])
        for h in range(4):
            scores[take, h] = crps(laws[:, h], marks, s, y[take, h])
    if not np.all(np.isfinite(scores)) or scores.min() < -1e-10:
        raise ArithmeticError("Invalid CRPS")
    margin = (q - fees[:, :4]) / fees[:, :4]
    decide = np.column_stack((stop_now(fees[:, :4], q), np.ones(len(rows), dtype=bool)))
    np.testing.assert_array_equal(decide.argmax(1) + 1, offset)
    origin = np.arange(len(rows))
    cost = fees[origin, offset - 1]
    result = records.assign(
        offset=offset,
        cost_wei=cost,
        kernel_cell=state,
        price_band=bands + 1,
        signal_first=vx[: len(rows), 0],
        signal_tail=vx[: len(rows), 1],
        **dict(zip(MARGIN, margin.T, strict=True)),
    )
    forecast = pd.DataFrame(
        dict(
            horizon=np.arange(1, 5),
            rmse=np.sqrt(squared.mean(0)),
            crps=scores.mean(0),
            mse=squared.mean(0),
        )
    )
    if raw_mean is not None:
        raw = np.square(raw_mean[: len(rows)] - y)
        forecast["encoder_rmse"] = np.sqrt(raw.mean(0))
    daily = pd.DataFrame(
        {
            **{f"sse_{h + 1}": squared[:, h] for h in range(4)},
            **{f"crps_sum_{h + 1}": scores[:, h] for h in range(4)},
        }
    )
    if raw_mean is not None:
        for h in range(4):
            daily[f"encoder_sse_{h + 1}"] = raw[:, h]
    daily["n"] = 1
    daily = daily.groupby(records.timestamp // 86400).sum().rename_axis("utc_day").reset_index()
    metrics = dict(
        n=len(rows),
        total_wei=int(cost.sum()),
        cost_wei=cost.mean(),
        regret_wei=(cost - fees.min(1)).mean(),
        accuracy=(offset == fees.argmin(1) + 1).mean(),
        rolling_cost_wei=fees[origin, result.rolling_offset - 1].mean(),
        integer_fallbacks=int(actions.integer_fallbacks.sum()),
        **{f"offset_{i}": int((offset == i).sum()) for i in range(1, 6)},
    )
    return result, forecast, metrics, daily


def verify_archive(role, arm, records, forecast):
    manifest = json.loads((FROZEN / role / "check.json").read_text())
    path = FROZEN / role / "evidence.npz"
    if digest(path) != manifest["evidence"]:
        raise ValueError(f"Evidence SHA mismatch for {role}")
    with np.load(path) as old:
        np.testing.assert_array_equal(records.parent_height, old["parent"])
        np.testing.assert_array_equal(records.timestamp, old["ts"])
        np.testing.assert_array_equal(records[FEE], old["fees"])
        expected_offset = old[f"{arm}_offset"]
        expected_state = old[f"{arm}_state"]
        expected_margin = old[f"{arm}_margin"]
        laws, marks, y = (old[f"{arm}_law"], old[f"{arm}_marks"], old["y"])
    fees = records[FEE].to_numpy()
    mean = np.einsum("ihm,im->ih", laws, marks)[expected_state]
    old_crps = [crps(laws[:, h], marks, expected_state, y[:, h]).mean() for h in range(4)]
    return dict(
        reference_sha256=manifest["evidence"],
        archive_different_offsets=int((records.offset != expected_offset).sum()),
        archive_different_cells=int((records.kernel_cell != expected_state).sum()),
        archive_max_abs_margin=float(np.abs(records[MARGIN].to_numpy() - expected_margin).max()),
        archive_delta_cost_wei=float(
            (records.cost_wei - fees[np.arange(len(y)), expected_offset - 1]).mean()
        ),
        archive_max_abs_rmse=float(
            np.max(np.abs(forecast.rmse - np.sqrt(np.mean((mean - y) ** 2, axis=0))))
        ),
        archive_max_abs_crps=float(np.max(np.abs(forecast.crps - old_crps))),
    )


def compare(result, base):
    cols = ["parent_height", "timestamp", "rolling_offset", *FEE]
    np.testing.assert_array_equal(result[cols].to_numpy(), base[cols].to_numpy())
    fees = result[FEE].to_numpy()
    idx = np.arange(len(result))
    days = Days(result.timestamp.to_numpy())
    pairs = []
    slices = []
    for name, reference in [("kairos", result.rolling_offset), ("e018", base.offset)]:
        ref = reference.to_numpy()
        delta = result.cost_wei.to_numpy() - fees[idx, ref - 1]
        changed = result.offset.to_numpy() != ref
        root = (result.offset.to_numpy() == 1) != (ref == 1)
        assert not delta[~changed].any()
        for span in (1, 3):
            avg, lo, hi = days.interval(delta, span=span)
            pairs.append(
                dict(
                    reference=name,
                    span_days=span,
                    delta_wei=avg,
                    lo_wei=lo,
                    hi_wei=hi,
                    n=len(delta),
                    cheaper=int((delta < 0).sum()),
                    dearer=int((delta > 0).sum()),
                    offset_changed=int(changed.sum()),
                    first_action_changed=int(root.sum()),
                )
            )
        groups = [("all", np.ones(len(result), bool))]
        for band in range(1, 5):
            groups.append((f"price_Q{band}", result.price_band.to_numpy() == band))
        if name == "e018":
            step = np.minimum(ref, result.offset.to_numpy()).astype(int) - 1
            near = np.abs(base[MARGIN].to_numpy()[idx, step.clip(max=3)]) < 0.002
            groups += [
                ("changed_near", changed & near),
                ("changed_far", changed & ~near),
                ("same_cell", result.kernel_cell == base.kernel_cell),
                ("changed_cell", result.kernel_cell != base.kernel_cell),
                ("root_near", base.margin_1.abs() < 0.002),
                ("root_far", base.margin_1.abs() >= 0.002),
            ]
        for group, mask in groups:
            difference = delta[mask]
            slices.append(
                dict(
                    reference=name,
                    group=group,
                    n=len(difference),
                    offset_changed=int(changed[mask].sum()),
                    first_action_changed=int(root[mask].sum()),
                    cheaper=int((difference < 0).sum()),
                    dearer=int((difference > 0).sum()),
                    saved_wei=int(-difference[difference < 0].sum()),
                    extra_wei=int(difference[difference > 0].sum()),
                    contribution_wei=float(difference.sum() / len(result)),
                    mean_abs_margin_shift=(
                        np.abs(result.margin_1 - base.margin_1)[mask].mean()
                        if name == "e018"
                        else np.nan
                    ),
                )
            )
    return pd.DataFrame(pairs), pd.DataFrame(slices)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def evaluate(checkpoint, role, frozen=False):
    from .data import get_blocks, get_training, training_rows

    start = time.monotonic()
    checkpoint = checkpoint.resolve()
    window, arch, seed, _ = checkpoint.relative_to(OUT).parts
    arm = {"mlp": "base", "activity": "activity"}[arch]
    if role == "testing":
        lock = json.loads((OUT / "selection.json").read_text())
        validation = checkpoint.parent / f"{checkpoint.stem}_validation"
        locked = (checkpoint, validation / "metrics.csv", validation / "manifest.json")
        if lock["role"] != "validation" or any(
            lock["sha256"].get(str(file.relative_to(ROOT))) != digest(file) for file in locked
        ):
            raise ValueError("Missing validation lock for requested checkpoint")
    if frozen:
        assert (
            window == "full"
            and seed == "s2026"
            and checkpoint.stem == "e018"
            and role == "validation"
        )
        dest = OUT / "archive_replay" / arch / role
    else:
        dest = checkpoint.parent / f"{checkpoint.stem}_{role}"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "manifest.json").exists():
        info = json.loads((dest / "manifest.json").read_text())
        if not frozen and digest(checkpoint) != info["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed after evaluation")
        for file, sha in info["files"].items():
            if digest(dest / file) != sha:
                raise ValueError(f"Changed result: {dest / file}")
        return
    blocks = get_blocks(role)
    tr = training_rows(blocks, window)
    rows = paper_origins(blocks, role)
    if tr[-1] + 5 >= rows[0] - 19:
        raise ValueError("Incomplete purge before evaluation")
    trained = checkpoint.parent / f"{checkpoint.stem}_validation/kernel.pkl.gz"
    if frozen:
        meta = json.loads((FROZEN / role / "inputs.json").read_text())
        files = [f"{arm}_train.npy", f"{arm}.npy"]
        for file in files:
            if digest(FROZEN / role / file) != meta["sha256"][file]:
                raise ValueError(f"Frozen signal digest mismatch: {file}")
        tx, vx = [np.load(FROZEN / role / file, mmap_mode="r")[:, :2] for file in files]
        raw_mean = None
    else:
        from .train import prediction_signals

        means = get_training(window)["means"]
        if role == "validation":
            tx = prediction_signals(blocks, np.arange(tr[0], tr[-1] + 2), checkpoint, means)
        vx, raw_mean = prediction_signals(
            blocks, np.arange(rows[0], rows[-1] + 4), checkpoint, means, return_horizons=True
        )
    if role == "validation":
        model = fit(blocks, tr, tx, n1=64)
        with gzip.open(dest / "kernel.pkl.gz", "wb", compresslevel=1) as stream:
            pickle.dump(model, stream, protocol=5)
        del tx
    else:
        ref_manifest = json.loads(trained.with_name("manifest.json").read_text())
        if (
            digest(trained) != ref_manifest["files"][trained.name]
            or digest(checkpoint) != ref_manifest["checkpoint_sha256"]
        ):
            raise ValueError("Mismatched validation kernel or weights")
        with gzip.open(trained, "rb") as stream:
            model = pickle.load(stream)
    records, forecasts, metrics, daily = score(
        blocks, rows, vx, model, role_outcomes(blocks, rows, role), raw_mean
    )
    if checkpoint.stem == "e018" or frozen:
        base = records
    else:
        base = pd.read_parquet(checkpoint.parent / f"e018_{role}/decisions.parquet")
    pairs, diagnostics = compare(records, base)
    key = dict(window=window, arch=arch, seed=int(seed[1:]), checkpoint=checkpoint.stem, role=role)
    for filename, frame in [
        ("metrics", pd.DataFrame([metrics])),
        ("forecast", forecasts),
        ("paired", pairs),
        ("diagnostics", diagnostics),
        ("forecast_daily", daily),
    ]:
        frame.assign(**key).to_csv(dest / f"{filename}.csv", index=False)
    records.to_parquet(dest / "decisions.parquet", index=False, compression="zstd")
    reference = {}
    if window == "full" and seed == "s2026" and checkpoint.stem == "e018":
        reference = verify_archive(role, arm, records, forecasts)
        if frozen:
            assert (
                reference["archive_different_offsets"] == reference["archive_different_cells"] == 0
            )
            assert (
                reference["archive_max_abs_margin"] < 1e-9
                and reference["archive_max_abs_crps"] < 1e-12
            )
    files = {f.name: digest(f) for f in dest.iterdir() if f.name != "manifest.json"}
    write_json(
        dest / "manifest.json",
        dict(
            **key,
            **reference,
            files=files,
            rolling_reference_sha256=digest(FROZEN / f"rolling_{role}.npy"),
            checkpoint_sha256=None if frozen else digest(checkpoint),
            n_train=len(tr),
            n_eval=len(rows),
            train_first=int(blocks.block_number.iloc[tr[0]]),
            train_last=int(blocks.block_number.iloc[tr[-1]]),
            eval_first=int(records.parent_height.iloc[0]),
            eval_last=int(records.parent_height.iloc[-1]),
            price_cuts=model["price_cuts"].tolist(),
            peak_rss_bytes=int(peak_rss_bytes()),
            seconds=time.monotonic() - start,
        ),
    )
    print(key, metrics["cost_wei"], "seconds", round(time.monotonic() - start, 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["validation", "testing"])
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--archived-signals", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for path in args.checkpoints:
        evaluate(path, args.role, args.archived_signals)


if __name__ == "__main__":
    main()
