"""One resumable CPU trajectory per network seed and training window."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..distributional_bellman.capacity import ROOT, load_fit, peak_rss_bytes, predict
from ..paper_ml_prototypes import CFG
from ..paper_timing_cohort import PAPER_WINDOWS
from ..paper_timing_ml import digest
from ..predictive_error.train import design
from ..temporal_bellman.encoders import TemporalEncoder, _standardize, _stats, predict_encoder

OUT = ROOT / "outputs/control_exp/epoch_history"
FROZEN = ROOT / "outputs/control_exp/predictive_error/validation"
EPOCHS = (18, 30, 50, 100, 200)
BATCH = CFG["batch"]
FULL_N = PAPER_WINDOWS["training"][1] - PAPER_WINDOWS["training"][0] + 1
MATCHED_STEPS = 18 * math.ceil(FULL_N / BATCH)
TCN = dict(arch="tcn", lag=20, channels=4, static_dim=74)


def make_model(arch):
    if arch == "activity":
        return TemporalEncoder(**TCN)
    if arch != "mlp":
        raise ValueError(arch)
    d1, d2 = CFG["hidden"]
    return nn.Sequential(
        nn.Linear(74, d1), nn.ReLU(), nn.Linear(d1, d2), nn.ReLU(), nn.Linear(d2, 68)
    )


def checkpoint_at_18(arch, state, directory):
    if arch == "mlp":
        ref = load_fit(64)
        expected = ref["model"].state_dict()
        expected_stats = [(ref["loc"], ref["scale"])]
    else:
        path = FROZEN / "activity.pt"
        assert digest(path) == json.loads((FROZEN / "inputs.json").read_text())["activity_sha256"]
        ref = torch.load(path, map_location="cpu", weights_only=True)
        expected = ref["model"]
        expected_stats = ref["stats"]
    delta = max(float((v - expected[k]).abs().max()) for k, v in state["model"].items())
    scaler_delta = max(
        float((x - y).abs().max())
        for fitted, original in zip(state["stats"], expected_stats, strict=True)
        for x, y in zip(fitted, original, strict=True)
    )
    audit = dict(parameter_max_abs=delta, scaler_max_abs=scaler_delta, updates=state["updates"])
    if arch == "activity":
        audit["shuffle_identical"] = torch.equal(ref["shuffle"], state["shuffle"])
        audit["loss_curve_max_abs"] = max(
            abs(a["loss"] - b["loss"])
            for a, b in zip(ref["history"], state["history"], strict=True)
        )
        audit["optimizer_max_abs"] = max(
            float((val - ref["optimizer"]["state"][index][key]).abs().max())
            for index, moment in state["optimizer"]["state"].items()
            for key, val in moment.items()
        )
    (directory / "archive_at_18.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("Archive check", audit, flush=True)


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def get_values(data, arch):
    # Copy before in-place MLP normalization; all cached input files are read-only.
    first, last = int(data["rows"][0]), int(data["rows"][-1])
    static = torch.from_numpy(data["static"][first : last + 1].copy())
    if arch == "mlp":
        loc, scale = _stats(static)
        static.sub_(loc).div_(scale).clamp_(-CFG["clip_sd"], CFG["clip_sd"])
        return None, static, [(loc, scale)]
    past = torch.from_numpy(data["sequence"][first - 19 : last + 1].copy())
    stats = [_stats(past), _stats(static)]
    past, static, _ = _standardize((past, static, torch.arange(len(static))), stats, 20, "cpu")
    return past, static, stats


def train(window, arch, seed):
    from .data import get_training

    started = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    data = get_training(window)
    n = len(data["rows"])
    per_epoch = math.ceil(n / BATCH)
    endpoints = {e * per_epoch: f"e{e:03}" for e in (EPOCHS if window == "full" else (18,))}
    if window != "full":
        endpoints[MATCHED_STEPS] = f"u{MATCHED_STEPS:06}"
    directory = OUT / window / arch / f"s{seed}"
    directory.mkdir(exist_ok=True, parents=True)
    contract = dict(
        window=window,
        arch=arch,
        seed=seed,
        n=n,
        batch=BATCH,
        torch=str(torch.__version__),
        cpu_threads=torch.get_num_threads(),
        epochs=list(EPOCHS) if window == "full" else [18],
        matched_updates=MATCHED_STEPS,
        learning_rate=CFG["learning_rate"],
        weight_decay=CFG["weight_decay"],
        aux_mse_weight=CFG["aux_mse_weight"],
        clip_sd=CFG["clip_sd"],
        device="cpu",
        schedule="constant",
        data_manifest_sha256=digest(OUT / "data" / window / "manifest.json"),
        trainer_sha256=digest(Path(__file__)),
    )
    past, static, stats = get_values(data, arch)
    y = torch.from_numpy(data["targets"].astype("f4"))
    groups = torch.from_numpy(data["labels"].astype("i8"))
    model = make_model(arch)
    opt = torch.optim.AdamW(
        model.parameters(), lr=CFG["learning_rate"], weight_decay=CFG["weight_decay"]
    )
    current = directory / "latest.pt"
    history = []
    updates = 0
    epoch = 0
    if current.exists():
        state = torch.load(current, map_location="cpu", weights_only=True)
        if state["contract"] != contract:
            raise ValueError(f"Different trajectory contract at {current}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        generator.set_state(state["shuffle"])
        torch.set_rng_state(state["torch_rng"])
        history, epoch, updates = state["history"], state["epoch"], state["updates"]
        # The only partial pass saved is the final update-matched endpoint.
        if updates < max(endpoints) and updates != epoch * per_epoch:
            raise ValueError("Unexpected intermediate partial epoch")
    prepare_seconds = time.monotonic() - started
    while updates < max(endpoints):
        start = time.monotonic()
        loss_sum = torch.zeros(())
        order = torch.randperm(n, generator=generator)
        seen = 0
        for ids in order.split(BATCH):
            if arch == "activity":
                prediction = model(past[ids], static[ids])
            else:
                prediction = model(static[ids])
            loss = F.cross_entropy(prediction[:, :64], groups[ids]) + CFG[
                "aux_mse_weight"
            ] * F.mse_loss(2 * prediction[:, 64:].sigmoid(), y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            seen += len(ids)
            loss_sum += loss.detach() * len(ids)
            updates += 1
            if updates == max(endpoints):
                break
        epoch += 1
        mean = float(loss_sum.item() / seen)
        if not math.isfinite(mean) or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ArithmeticError(f"Nonfinite fit at {directory}, epoch {epoch}")
        history.append(
            dict(
                epoch=epoch,
                updates=updates,
                seen=seen,
                epoch_complete=seen == n,
                loss=mean,
                seconds=time.monotonic() - start,
                peak_rss_bytes=peak_rss_bytes(),
            )
        )
        state = dict(
            config=TCN if arch == "activity" else {"arch": arch},
            contract=contract,
            stats=stats,
            epoch=epoch,
            updates=updates,
            history=history,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            shuffle=generator.get_state(),
            torch_rng=torch.get_rng_state(),
            prepare_seconds=prepare_seconds,
        )
        # Write the immutable milestone first, so an interrupted copy of latest can be replayed.
        if updates in endpoints:
            target = directory / (endpoints[updates] + ".pt")
            if target.exists():
                old = torch.load(target, map_location="cpu", weights_only=True)
                if old["contract"] != contract or any(
                    not torch.equal(v, old["model"][k]) for k, v in state["model"].items()
                ):
                    raise ValueError(f"Refusing to overwrite a different milestone at {target}")
            else:
                save(target, state)
            if window == "full" and seed == 2026 and epoch == 18:
                checkpoint_at_18(arch, state, directory)
        save(current, state)
        print(
            f"{window} {arch} {seed} epoch={epoch} updates={updates} loss={mean:.7f} "
            f"s={history[-1]['seconds']:.2f}",
            flush=True,
        )
    (directory / "trajectory.json").write_text(
        json.dumps(
            {
                "contract": contract,
                "history": history,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "prepare_seconds": prepare_seconds,
                "peak_rss_bytes": peak_rss_bytes(),
                "checkpoints": {
                    tag: digest(directory / (tag + ".pt")) for tag in endpoints.values()
                },
            },
            indent=2,
        )
        + "\n"
    )


def prediction_signals(blocks, rows, checkpoint, means, return_horizons=False):
    """Use the archive's CPU inference batch boundaries for each network."""
    torch.set_num_threads(2)
    rows = np.asarray(rows)
    if rows.ndim != 1 or not len(rows) or np.any(np.diff(rows) != 1):
        raise ValueError("Consecutive parent rows required")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    proj = np.column_stack((means[:, 0], means[:, 1:].mean(1)))
    out = np.empty((len(rows), 2))
    horizons = np.empty((len(rows), 4)) if return_horizons else None
    if state["config"]["arch"] == "mlp":
        loc, scale = state["stats"][0]
        model = make_model("mlp")
        model.load_state_dict(state["model"])
        fit = dict(model=model.eval(), centers=means, loc=loc, scale=scale)
        batches = np.array_split(rows, math.ceil(len(rows) / 16384))
    else:
        seq, static = design(blocks, rows[0], rows[-1])
        batches = (b for b in np.array_split(rows, [*range(65536, len(rows), 65536)]))
    for batch in batches:
        if state["config"]["arch"] == "mlp":
            probs = predict(blocks, batch, fit)
        else:
            probs = predict_encoder(
                seq, static, batch - rows[0] + 19, checkpoint, device="cpu"
            ).astype(float)
            probs /= probs.sum(1, keepdims=True)
        sl = slice(batch[0] - rows[0], batch[-1] - rows[0] + 1)
        out[sl] = probs @ proj
        if return_horizons:
            horizons[sl] = probs @ means
    return (out, horizons) if return_horizons else out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=("full", "30d", "90d"))
    parser.add_argument("arch", choices=("mlp", "activity"))
    parser.add_argument("seeds", nargs="+", type=int)
    args = parser.parse_args()
    for seed in args.seeds:
        train(args.window, args.arch, seed)


if __name__ == "__main__":
    main()
