"""Fit BK on the joint law and refuse a discrepancy before chronological training."""

import json
from pathlib import Path

import numpy as np
import torch

from ..full_control import features
from ..paper_timing_ml import digest
from . import data, kernel
from .policy import CFG, OUT, Policy, menu, temperature

CHECKPOINT = OUT / "checkpoints/BK__M4__13__43.pt"


def write_checkpoint(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def fingerprint(*files):
    folder = Path(__file__).parent
    return {f: digest(folder / f) for f in ("config.json", "policy.py", "data.py", *files)} | {
        "inputs": digest(OUT / "data/manifest.json")
    }


def train(market, m, tips):
    seed = CFG["seeds"][0]
    torch.manual_seed(seed)
    net = Policy(len(tips))
    opt = torch.optim.Adam(net.parameters(), lr=CFG["kernel_lr"])
    stamp = fingerprint("kernel.py", "parity.py")
    train_data = data.load("train")
    total = CFG["kernel_steps"]
    roots = np.random.default_rng(seed).integers(len(train_data["origins"]), size=total)
    trace = []
    if CHECKPOINT.exists():
        ck = torch.load(CHECKPOINT, weights_only=True)
        assert ck["stamp"] == stamp
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["optimizer"])
        trace = ck["trace"]
    fit = kernel.curve()
    laws = [kernel.Law(k, tips, m, fit, torch.float32) for k in market["kernels"]]
    for i in range(len(trace), total):
        at = roots[i]
        band = int(train_data["bands"][at])
        p = train_data["fees"][at : at + 1, :1]
        s = train_data["states"][at : at + 1, :1].astype(int)
        temp = temperature(i + 1, total)
        opt.zero_grad(set_to_none=True)
        v = kernel.tables(laws[band], band, p, s, net, temp, root_only=True)[0, 0, 0]
        v.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        assert torch.isfinite(v) and (i != 0 or grad > 0)
        opt.step()
        trace.append(
            dict(
                step=i + 1,
                origin=int(train_data["origins"][at]),
                band=band,
                cost=v.item(),
                grad=grad.item(),
                temperature=temp,
            )
        )
        if (i + 1) % 16 == 0:
            write_checkpoint(
                CHECKPOINT,
                dict(stamp=stamp, trace=trace, net=net.state_dict(), optimizer=opt.state_dict()),
            )
            print("BK", trace[-1], flush=True)
    return net.double(), trace


def run(split="validation"):
    if not (OUT / "reference/reproduction.json").exists():
        raise ValueError("Reproduce archive first")
    data.prepare()
    market = features.load_models()["activity"]
    m, tips = menu("M4")
    net, trace = train(market, m, tips)
    dest = OUT / f"parity_{split}.json"
    audit = kernel.audit(market, data.load(split), tips, m, net, trace[-1]["temperature"], dest)
    audit.update(
        steps=len(trace), checkpoint_sha256=digest(CHECKPOINT), first_gradient=trace[0]["grad"]
    )
    dest.write_text(json.dumps(audit, indent=2) + "\n")
    print(split, audit, flush=True)


if __name__ == "__main__":
    run()
