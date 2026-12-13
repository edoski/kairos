"""Fit an encoder on the registered chronological prefix and keep all epoch checkpoints."""

import argparse
import json

import torch

from ..paper_timing_cohort import paper_origins
from . import data, encoders


def model_name(arch, loss, lag):
    return f"{arch}_{loss}_l{lag}"


def contract():
    reg = json.loads((data.OUTPUT / "preregistration.json").read_text())
    if data.digest(data.ROOT / reg["protocol"]) != reg["protocol_sha256"]:
        raise ValueError("Preregistered protocol changed")
    return reg


def fit_one(blocks, rows, inputs, reference, labels, split, arch, loss, lag):
    reg = contract()
    if (data.OUTPUT / "freeze.json").exists():
        raise ValueError("The study is frozen")
    name = model_name(arch, loss, lag)
    if split in ("development", "full") or lag != reg["lag"]:
        gate = "nomination.json" if split in ("development", "full") else "lag_gate.json"
        decision = json.loads((data.OUTPUT / gate).read_text())
        if gate == "nomination.json" and name != decision["model"]:
            raise ValueError("Fit differs from nomination")
        if gate == "lag_gate.json" and not (
            decision["open"]
            and arch == decision["arch"]
            and loss == decision["loss"]
            and lag in reg["conditional_lags"]
        ):
            raise ValueError("Long-history fit outside protocol")
    dest = data.OUTPUT / "checkpoints" / split / (name + ".pt")
    library = reference["library"]
    encoders.fit_encoder(
        *inputs,
        rows,
        library["paths"],
        labels,
        library["variogram"],
        dest,
        arch=arch,
        loss=loss,
        lag=lag,
        epochs=reg["epochs"],
        batch=reg["batch"],
        seed=reg["seed"],
    )
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["fold1", "fold2", "development", "full"])
    parser.add_argument("arch", choices=["tcn", "gru"])
    parser.add_argument("loss", nargs="+", choices=["original", "joint"])
    parser.add_argument("--lag", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    blocks = data.read_role("training")
    rows = (
        paper_origins(blocks, "training")
        if args.split == "full"
        else data.folds(blocks)[args.split][0]
    )
    reference, labels = data.prefix_codebook(blocks, rows)
    inputs = data.network_inputs(blocks)
    for loss in args.loss:
        fit_one(blocks, rows, inputs, reference, labels, args.split, args.arch, loss, args.lag)


if __name__ == "__main__":
    main()
