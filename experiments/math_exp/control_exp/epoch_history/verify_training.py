"""Reconcile checkpoint hashes, Adam counters, sample budgets and batch permutation RNGs."""

import json
import math

import torch

from ..paper_timing_ml import digest
from .train import BATCH, EPOCHS, MATCHED_STEPS, OUT


def verify_all():
    verified = {}
    for window in ("full", "30d", "90d"):
        mpath = OUT / "data" / window / "manifest.json"
        n = json.loads(mpath.read_text())["n"]
        per_epoch = math.ceil(n / BATCH)
        steps = (
            {f"e{e:03}": e * per_epoch for e in EPOCHS}
            if window == "full"
            else {"e018": 18 * per_epoch, f"u{MATCHED_STEPS:06}": MATCHED_STEPS}
        )
        total = max(steps.values())
        for seed in (2026, 2027) if window == "full" else (2026,):
            # One independent permutation per pass, including the final truncated pass.
            rng = torch.Generator().manual_seed(seed)
            endpoint_epochs = {math.ceil(s / per_epoch) for s in steps.values()}
            expected_rngs = {}
            for epoch in range(1, max(endpoint_epochs) + 1):
                torch.randperm(n, generator=rng)
                if epoch in endpoint_epochs:
                    expected_rngs[epoch] = rng.get_state()
            for arch in ("mlp", "activity"):
                directory = OUT / window / arch / f"s{seed}"
                manifest = directory / "trajectory.json"
                record = json.loads(manifest.read_text())
                contract = record["contract"]
                assert (
                    contract["n"] == n
                    and contract["window"] == window
                    and contract["arch"] == arch
                    and contract["seed"] == seed
                    and contract["data_manifest_sha256"] == digest(mpath)
                    and contract["cpu_threads"] == 2
                    and contract["schedule"] == "constant"
                    and contract["learning_rate"] == 0.001
                    and contract["weight_decay"] == 0.0001
                    and contract["clip_sd"] == 8
                    and contract["aux_mse_weight"] == 0.25
                    and contract["batch"] == BATCH
                    and contract["device"] == "cpu"
                )
                assert set(record["checkpoints"]) == set(steps)
                history = record["history"]
                assert len(history) == math.ceil(total / per_epoch)
                seen = 0
                for i, row in enumerate(history, start=1):
                    last = min(total, i * per_epoch)
                    batches = last - (i - 1) * per_epoch
                    expected = min(n, BATCH * batches)
                    assert row["epoch"] == i and row["updates"] == last
                    assert row["seen"] == expected and row["epoch_complete"] == (expected == n)
                    assert math.isfinite(row["loss"]) and row["seconds"] > 0
                    seen += expected
                for tag, count in steps.items():
                    path = directory / f"{tag}.pt"
                    assert digest(path) == record["checkpoints"][tag]
                    state = torch.load(path, weights_only=True, map_location="cpu")
                    assert state["contract"] == contract and state["updates"] == count
                    assert state["history"] == history[: state["epoch"]]
                    assert torch.equal(state["shuffle"], expected_rngs[state["epoch"]])
                    (group,) = state["optimizer"]["param_groups"]
                    assert group["lr"] == 0.001 and group["weight_decay"] == 0.0001
                    assert group["betas"] == (0.9, 0.999) and group["eps"] == 1e-8
                    assert all(
                        int(moment["step"]) == count
                        and torch.isfinite(moment["exp_avg"]).all()
                        and torch.isfinite(moment["exp_avg_sq"]).all()
                        for moment in state["optimizer"]["state"].values()
                    )
                    assert all(torch.isfinite(p).all() for p in state["model"].values())
                verified[str(directory.relative_to(OUT))] = dict(
                    trajectory_sha256=digest(manifest),
                    samples_over_trajectory=seen,
                    full_epochs=sum(row["epoch_complete"] for row in history),
                    final_epoch_samples=history[-1]["seen"],
                    final_updates=total,
                    steps_per_full_epoch=per_epoch,
                    checkpoints_by_update=steps,
                    training_seconds=sum(row["seconds"] for row in history),
                    preparation_seconds=record["prepare_seconds"],
                    peak_rss_bytes=record["peak_rss_bytes"],
                )
    for arch in ("mlp", "activity"):
        audit = json.loads((OUT / "full" / arch / "s2026/archive_at_18.json").read_text())
        assert audit["parameter_max_abs"] == audit["scaler_max_abs"] == 0
        if arch == "activity":
            assert audit["loss_curve_max_abs"] == audit["optimizer_max_abs"] == 0
            assert audit["shuffle_identical"]
    result = dict(
        trajectories=verified,
        status="PASS",
        n_checkpoints=sum(len(row["checkpoints_by_update"]) for row in verified.values()),
    )
    path = OUT / "training_verification.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path, result["status"], result["n_checkpoints"], flush=True)


if __name__ == "__main__":
    verify_all()
