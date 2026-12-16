"""Chronological ablation at fixed optimizer budget. No policy selection on test."""

import copy
import hashlib
import json
import time

import numpy as np
import torch

from ..paper_timing_ml import digest
from . import data, parity
from .policy import CFG, OUT, UNIT, Policy, chronological, menu, paths, temperature
from .replay import Evaluator


def batches(n, seed):
    rng = np.random.default_rng(seed)
    size = CFG["batch"] * CFG["steps"]
    draws = np.concatenate([rng.permutation(n) for _ in range((size + n - 1) // n)])
    return draws[:size].reshape(-1, CFG["batch"])


def forward(net, enc, arm, tape, ix):
    fee = torch.as_tensor(tape["fees"][ix] / UNIT, dtype=torch.float32)
    cells = torch.as_tensor(tape["states"][ix], dtype=torch.long)
    bands = torch.as_tensor(tape["bands"][ix], dtype=torch.long)[:, None].expand_as(cells)
    steps = torch.arange(5).expand_as(cells)
    weights = None
    if arm == "D":
        weights = data.continuous(enc, tape["history"][ix], tape["static"][ix])
    elif arm == "C":
        weights = torch.as_tensor(tape["weights"][ix])
    return net(fee, cells, bands, steps, weights), fee


@torch.no_grad()
def predict(net, enc, arm, tape, ev, tips, m, temp):
    plans, soft, hard = [], [], []
    for pos in range(0, len(tape["origins"]), 1024):
        ix = slice(pos, pos + 1024)
        scores, fee = forward(net, enc, arm, tape, ix)
        plans.append(paths(scores, tips))
        args = (
            scores.double(),
            fee.double(),
            torch.tensor(tips / UNIT),
            torch.tensor(ev.hazards(tips, ix), dtype=torch.float64),
            m / UNIT,
            temp,
        )
        soft.append(chronological(*args))
        hard.append(chronological(*args, hard=True))
    plan = np.concatenate(plans)
    hard = torch.cat(hard).numpy()
    soft = torch.cat(soft).numpy()
    assert np.isfinite(soft).all() and np.isfinite(hard).all()
    return plan, hard, soft


def norms(model):
    return float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True))


def difference(left, right):
    return float(torch.sqrt(sum(((left[k] - right[k]) ** 2).sum() for k in left)))


def train_one(arm, level, days, seed, train, validation, train_ev, val_ev, stamp):
    key = f"{arm}__{level}__{days}__{seed}"
    path = OUT / "checkpoints" / f"{key}.pt"
    m, tips = menu(level)
    torch.manual_seed(seed)
    net = Policy(len(tips))
    enc = data.encoder() if arm == "D" else None
    groups = [dict(params=net.parameters(), lr=CFG["lr"])]
    if enc is not None:
        groups.append(dict(params=enc.parameters(), lr=CFG["encoder_lr"]))
        initial = copy.deepcopy(enc.state_dict())
    optimizer = torch.optim.Adam(groups)
    draws = batches(len(train["origins"]), seed)
    identity = dict(
        key=key,
        stamp=stamp,
        batches=hashlib.sha256(draws.tobytes()).hexdigest(),
        tips=tips.tolist(),
        m=m,
        origins=len(train["origins"]),
    )
    best, trace, start = None, [], 0
    if path.exists():
        saved = torch.load(path, weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(f"{path}: changed experiment")
        best, trace, start = saved["best"], saved["trace"], saved["step"]
        net.load_state_dict(saved["net"])
        optimizer.load_state_dict(saved["optimizer"])
        if enc is not None:
            enc.load_state_dict(saved["enc"])
    bids = torch.as_tensor(tips / UNIT, dtype=torch.float32)
    for step in range(start + 1, CFG["steps"] + 1):
        ix = draws[step - 1]
        temp = temperature(step, CFG["steps"])
        optimizer.zero_grad(set_to_none=True)
        scores, fee = forward(net, enc, arm, train, ix)
        hazard = torch.from_numpy(train_ev.hazards(tips, ix))
        loss = chronological(scores, fee, bids, hazard, m / UNIT, temp).mean()
        loss.backward()
        grad = norms(net)
        grad_encoder = norms(enc) if enc is not None else 0.0
        assert torch.isfinite(loss) and (
            step > 1 or (grad > 0 and (enc is None or grad_encoder > 0))
        )
        optimizer.step()
        trace.append(
            dict(step=step, temp=temp, loss=loss.item(), grad=grad, encoder_grad=grad_encoder)
        )
        if step % CFG["validate_every"] == 0:
            plan, hard, soft = predict(net, enc, arm, validation, val_ev, tips, m, temp)
            audit = val_ev.score(plan, m, key)
            np.testing.assert_allclose(hard, audit.objective, atol=1e-6, rtol=0)
            criterion = float(audit.objective.mean())
            trace[-1].update(val_hard=criterion, val_soft=float(soft.mean()))
            if best is None or criterion < best["criterion"]:
                best = dict(
                    criterion=criterion,
                    step=step,
                    temp=temp,
                    net=copy.deepcopy(net.state_dict()),
                    enc=None,
                    encoder_delta=0.0,
                )
                if enc is not None:
                    best.update(
                        enc=copy.deepcopy(enc.state_dict()),
                        encoder_delta=difference(initial, enc.state_dict()),
                    )
                    assert best["encoder_delta"] > 0
                    assert not torch.equal(
                        initial["input.weight"], enc.state_dict()["input.weight"]
                    )
            parity.write_checkpoint(
                path,
                dict(
                    identity=identity,
                    step=step,
                    trace=trace,
                    best=best,
                    net=net.state_dict(),
                    enc=enc.state_dict() if enc is not None else None,
                    optimizer=optimizer.state_dict(),
                ),
            )
    assert best is not None
    return dict(
        key=key,
        days=days,
        seed=seed,
        arm=arm,
        level=level,
        origins=identity["origins"],
        batches=identity["batches"],
        sha256=digest(path),
        step=best["step"],
        val_hard=best["criterion"],
        val_soft=trace[best["step"] - 1]["val_soft"],
        first_grad=trace[0]["grad"],
        first_encoder_grad=trace[0]["encoder_grad"],
        encoder_delta=best["encoder_delta"],
        max_grad=max(row["grad"] for row in trace),
    )


def run():
    data.prepare()
    proof = json.loads((OUT / "parity_validation.json").read_text())
    assert proof["max_score_error_wei"] <= CFG["tolerance_wei"]
    assert proof["checkpoint_sha256"] == digest(parity.CHECKPOINT)
    assert proof["min_gap_all_floors_wei"] >= -CFG["tolerance_wei"]
    torch.set_num_threads(2)
    stamp = parity.fingerprint("replay.py", "train.py")
    val = data.load("validation")
    val_ev = Evaluator(val["origins"])
    results = []
    for days in reversed(CFG["days"]):
        train = data.load("train", days)
        train_ev = Evaluator(train["origins"])
        for level in CFG["levels"] if days == 13 else ["M4"]:
            for seed in CFG["seeds"]:
                for arm in ("B", "C", "D"):
                    start = time.monotonic()
                    row = train_one(arm, level, days, seed, train, val, train_ev, val_ev, stamp)
                    results.append(row)
                    print(
                        row["key"],
                        row["step"],
                        round(row["val_hard"], 7),
                        "encoder delta",
                        round(row["encoder_delta"], 6),
                        "seconds",
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
                assert len({r["batches"] for r in results[-3:]}) == 1
    tmp = OUT / "training.tmp"
    tmp.write_text(json.dumps(results, indent=2) + "\n")
    tmp.replace(OUT / "training.json")


if __name__ == "__main__":
    run()
