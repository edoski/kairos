"""Continue the full activity TCN, updating AdamW's next LR after the guide score."""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..epoch_history.data import get_blocks, get_training
from ..epoch_history.train import BATCH, get_values, make_model, save
from ..paper_timing_ml import digest
from ..predictive_error.train import design
from ..temporal_bellman.encoders import _standardize, _values
from . import donors
from .prepare import EPOCHS, N, OUT, PLAN, SEEDS, STEPS, fixed, load, lock, read, rows_for

RULE = PLAN["scheduler"]


def advance(value, best, bad, lr):
    if value <= best - RULE["min_delta"]:
        return value, 0, lr
    if bad + 1 == RULE["patience"]:
        return best, 0, max(RULE["floor"], lr * RULE["factor"])
    return best, bad + 1, lr


def guide_inputs(blocks, rows, stats):
    seq, static = design(blocks, rows[0], rows[-1])
    return _standardize(_values(seq, static, rows - rows[0] + 19, 20), stats, 20, "cpu")


@torch.inference_mode()
def measure(network, inputs, a, d):
    network.eval()
    past, static, positions = inputs
    weights = np.empty(a.shape, dtype=float)
    for ids in positions.split(4096):
        weights[ids.numpy()] = network(past[ids], static[ids])[:, :64].softmax(1).numpy()
    weights /= weights.sum(1, keepdims=True)
    network.train()
    return float(donors.score(weights, a, d).mean())


def train(seed):
    assert seed in SEEDS
    torch.set_num_threads(2)
    audit = read(OUT / "audit.json")
    assert audit["contract"] == read(OUT / "plan.json")["contract"]
    proof = audit["seeds"][str(seed)]
    src = fixed(seed, 18)
    assert proof["fixed_sha256"]["18"] == digest(src)
    directory = OUT / f"s{seed}"
    directory.mkdir(exist_ok=True)
    contract = dict(seed=seed, trainer=digest(Path(__file__)), audit=digest(OUT / "audit.json"),
                    start=digest(src), optimizer="AdamW", schedule=RULE, epochs=EPOCHS)
    latest = directory / "latest.pt"
    base = load(src)
    state = load(latest) if latest.exists() else base
    if latest.exists():
        assert state["contract"] == contract
    else:
        state = dict(base, contract=contract, curve=[])
    if state["epoch"] < 100:
        for name, sha in audit["cache"].items():
            assert digest(OUT / name) == sha
        a, d = (np.load(OUT / name) for name in ("guide.npy", "D.npy"))
        blocks = get_blocks("validation")
        guide = guide_inputs(blocks, rows_for(blocks, "guide"), state["stats"])
        del blocks
        data = get_training("full")
        past, static, stats = get_values(data, "activity")
        torch.testing.assert_close(stats, base["stats"], rtol=0, atol=0)
        y = torch.from_numpy(data["targets"].astype("f4"))
        groups = torch.from_numpy(data["labels"].astype("i8"))
        del data
        model = make_model("activity")
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        generator = torch.Generator()
        generator.set_state(state["shuffle"])
        torch.set_rng_state(state["torch_rng"])
        fixed_history = load(fixed(seed, 100))["history"]
        if not state["curve"]:
            value = measure(model, guide, a, d)
            state["curve"].append(dict(epoch=18, updates=18*STEPS, guide_crps=value,
                                       best=value, bad=0, lr=.001, next_lr=.001, reduced=False,
                                       loss=state["history"][-1]["loss"], order_sha256=""))
        for epoch in range(state["epoch"] + 1, 101):
            start = time.monotonic()
            previous = state["curve"][-1]
            lr = opt.param_groups[0]["lr"]
            assert lr == previous["next_lr"]
            order = torch.randperm(N, generator=generator)
            signature = hashlib.sha256(order.numpy()).hexdigest()
            assert signature == proof["order_sha256"][str(epoch)]
            loss_sum = torch.zeros(())
            for ids in order.split(BATCH):
                prediction = model(past[ids], static[ids])
                loss = F.cross_entropy(prediction[:, :64], groups[ids]) + .25 * F.mse_loss(
                    2 * prediction[:, 64:].sigmoid(), y[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                state["updates"] += 1
                loss_sum += loss.detach() * len(ids)
            mean = loss_sum.item() / N
            assert np.isfinite(mean) and state["updates"] == epoch * STEPS
            if lr == .001:
                assert mean == fixed_history[epoch - 1]["loss"], (mean, fixed_history[epoch - 1])
            value = measure(model, guide, a, d)
            best, bad, next_lr = advance(value, previous["best"], previous["bad"], lr)
            opt.param_groups[0]["lr"] = next_lr
            assert torch.equal(torch.get_rng_state(), base["torch_rng"])
            state["curve"].append(dict(epoch=epoch, updates=state["updates"], guide_crps=value,
                                       best=best, bad=bad, lr=lr, next_lr=next_lr,
                                       reduced=next_lr < lr, loss=mean, order_sha256=signature))
            state["history"].append(dict(epoch=epoch, updates=state["updates"], seen=N,
                                         epoch_complete=True, loss=mean, seconds=time.monotonic()-start))
            state.update(epoch=epoch, model=model.state_dict(), optimizer=opt.state_dict(),
                         shuffle=generator.get_state(), torch_rng=torch.get_rng_state())
            if epoch in EPOCHS:
                target = directory / f"e{epoch:03}.pt"
                if target.exists():
                    old = load(target)
                    for key in ["curve", "model", "optimizer", "shuffle", "torch_rng", "contract"]:
                        torch.testing.assert_close(old[key], state[key], rtol=0, atol=0)
                else:
                    save(target, state)
            save(latest, state)
            print(seed, epoch, state["updates"], lr, value, next_lr, round(time.monotonic()-start, 2),
                  flush=True)
    assert state["updates"] == 57800 and len(state["curve"]) == 83
    lock(directory / "trajectory.json", dict(contract=contract, curve=state["curve"],
         checkpoints={str(e):digest(directory / f"e{e:03}.pt") for e in EPOCHS[1:]}))


if __name__ == "__main__":
    train(int(sys.argv[1]))
