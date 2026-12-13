"""Reconcile both training plans and replay epoch 31 from the adaptive milestone in RAM."""

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..epoch_history.data import get_blocks, get_training
from ..epoch_history.train import BATCH, TCN, get_values, make_model
from ..paper_timing_ml import digest
from . import prepare, train
from .prepare import EPOCHS, OUT, PLAN, SEEDS, STEPS, N, fixed, load, lock, read, rows_for


def verify_curve(curve, history, fixed_history, signatures):
    """Reconstruct the schedule from scores alone, without calling train.advance."""
    assert len(history) == 100 and history[:18] == fixed_history[:18]
    best, failures, rate = math.inf, 0, 0.001
    cuts = []
    for epoch, row in zip(range(18, 101), curve, strict=True):
        record = history[epoch - 1]
        assert row["epoch"] == record["epoch"] == epoch
        assert row["updates"] == record["updates"] == epoch * STEPS
        assert record["seen"] == N and record["epoch_complete"]
        assert row["order_sha256"] == (signatures[str(epoch)] if epoch > 18 else "")
        assert row["loss"] == record["loss"] and math.isfinite(row["loss"])
        if not cuts:
            assert row["loss"] == fixed_history[epoch - 1]["loss"]
        score = row["guide_crps"]
        assert 0 <= score <= 2 and row["lr"] == rate
        if score <= best - 1e-5:
            best, failures = score, 0
        else:
            failures += 1
        if failures == 5:
            failures = 0
            rate = max(1e-5, rate / 2)
        if rate < row["lr"]:
            cuts.append(epoch)
        assert row["best"] == best and row["bad"] == failures
        assert row["next_lr"] == rate and row["reduced"] == (rate < row["lr"])
    return cuts


def verify_moments(state, original_group, rate):
    optimizer = state["optimizer"]
    assert optimizer["param_groups"] == [dict(original_group, lr=rate)]
    assert set(optimizer["state"]) == set(original_group["params"])
    for idx, weight in zip(original_group["params"], state["model"].values(), strict=True):
        moment = optimizer["state"][idx]
        assert moment["step"].item() == state["updates"]
        assert moment["exp_avg"].shape == moment["exp_avg_sq"].shape == weight.shape
        assert all(
            torch.isfinite(x).all() for x in (weight, moment["exp_avg"], moment["exp_avg_sq"])
        )
        assert (moment["exp_avg_sq"] >= 0).all()


def replay_31(checkpoint, row, tensors, guide):
    state = load(checkpoint)
    past, static, labels, targets = tensors
    model = make_model("activity")
    model.load_state_dict(state["model"])
    optimizer = torch.optim.AdamW(model.parameters())
    optimizer.load_state_dict(state["optimizer"])
    assert optimizer.param_groups[0]["lr"] == row["lr"]
    rng = torch.Generator().set_state(state["shuffle"])
    torch.set_rng_state(state["torch_rng"])
    order = torch.randperm(N, generator=rng)
    assert hashlib.sha256(order.numpy()).hexdigest() == row["order_sha256"]
    total = torch.zeros(())
    for ids in order.split(BATCH):
        pred = model(past[ids], static[ids])
        loss = F.cross_entropy(pred[:, :64], labels[ids]) + 0.25 * F.mse_loss(
            2 * pred[:, 64:].sigmoid(), targets[ids]
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.detach() * len(ids)
    assert total.item() / N == row["loss"]
    assert train.measure(model, *guide) == row["guide_crps"]
    assert torch.equal(torch.get_rng_state(), state["torch_rng"])
    assert all(v["step"].item() == row["updates"] for v in optimizer.state.values())
    return dict(epoch=31, loss=row["loss"], guide_crps=row["guide_crps"], updates=row["updates"])


def verify_seed(seed, proof, tensors, guide):
    directory = OUT / f"s{seed}"
    trajectory = read(directory / "trajectory.json")
    curve = trajectory["curve"]
    contract = trajectory["contract"]
    assert contract == dict(
        seed=seed,
        trainer=digest(Path(train.__file__)),
        audit=digest(OUT / "audit.json"),
        start=digest(fixed(seed, 18)),
        optimizer="AdamW",
        schedule=PLAN["scheduler"],
        epochs=EPOCHS,
    )
    for key, value in prepare.audit(seed).items():
        assert proof[key] == value
    latest = load(directory / "latest.pt")
    history = latest["history"]
    cuts = verify_curve(curve, history, load(fixed(seed, 100))["history"], proof["order_sha256"])
    model = make_model("activity")
    scores = {}
    for epoch in EPOCHS:
        ref = load(fixed(seed, epoch))
        (group,) = ref["optimizer"]["param_groups"]
        verify_moments(ref, group, 0.001)
        model.load_state_dict(ref["model"])
        scores[str(epoch)] = train.measure(model, *guide)
        row = curve[epoch - 18]
        if epoch == 18:
            assert scores["18"] == row["guide_crps"]
            continue
        path = directory / f"e{epoch:03}.pt"
        assert digest(path) == trajectory["checkpoints"][str(epoch)]
        state = load(path)
        assert state["contract"] == contract and state["config"] == TCN
        assert state["epoch"] == epoch and state["updates"] == epoch * STEPS
        assert state["history"] == history[:epoch] and state["curve"] == curve[: epoch - 17]
        for key in ("stats", "shuffle", "torch_rng"):
            torch.testing.assert_close(state[key], ref[key], rtol=0, atol=0)
        verify_moments(state, group, row["next_lr"])
        model.load_state_dict(state["model"])
        assert train.measure(model, *guide) == row["guide_crps"]
        if row["lr"] == 0.001:
            torch.testing.assert_close(state["model"], ref["model"], rtol=0, atol=0)
            torch.testing.assert_close(
                state["optimizer"]["state"], ref["optimizer"]["state"], rtol=0, atol=0
            )
        if epoch == 100:
            for key, value in state.items():
                if key in ("model", "optimizer", "stats", "shuffle", "torch_rng"):
                    torch.testing.assert_close(latest[key], value, rtol=0, atol=0)
                else:
                    assert latest[key] == value
    replay = replay_31(directory / "e030.pt", curve[31 - 18], tensors, guide)
    return dict(
        trajectory_sha256=digest(directory / "trajectory.json"),
        fixed_sha256=proof["fixed_sha256"],
        adaptive_sha256={"18": contract["start"], **trajectory["checkpoints"]},
        fixed_guide_crps=scores,
        cuts_after_epoch=cuts,
        loss_identical_through=cuts[0] if cuts else 100,
        full_orders_verified=len(proof["order_sha256"]),
        updates=history[-1]["updates"],
        restart=replay,
    )


def main():
    torch.set_num_threads(2)
    audit = read(OUT / "audit.json")
    assert read(OUT / "plan.json") == dict(plan=PLAN, contract=audit["contract"])
    assert audit["contract"] == dict(
        protocol=digest(prepare.HERE / "protocol.json"),
        archive=digest(prepare.OLD / "manifest.json"),
        donors=digest(prepare.HERE / "donors.py"),
        prepare=digest(prepare.HERE / "prepare.py"),
    )
    for name, sha in audit["cache"].items():
        assert digest(OUT / name) == sha
    data = get_training("full")
    past, static, stats = get_values(data, "activity")
    tensors = (
        past,
        static,
        torch.from_numpy(data["labels"].astype("i8")),
        torch.from_numpy(data["targets"].astype("f4")),
    )
    del data
    blocks = get_blocks("validation")
    inputs = train.guide_inputs(blocks, rows_for(blocks, "guide"), stats)
    del blocks
    guide = inputs, np.load(OUT / "guide.npy"), np.load(OUT / "D.npy")
    checks = {}
    for seed in SEEDS:
        torch.testing.assert_close(stats, load(fixed(seed, 18))["stats"], rtol=0, atol=0)
        checks[str(seed)] = verify_seed(seed, audit["seeds"][str(seed)], tensors, guide)
        print(seed, "Training and restart verified", checks[str(seed)]["restart"], flush=True)
    lock(OUT / "training_checks.json", dict(status="PASS", seeds=checks))


if __name__ == "__main__":
    main()
