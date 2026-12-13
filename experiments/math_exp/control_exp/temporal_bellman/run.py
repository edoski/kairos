"""Reproduce the registered experiment or verify a completed independent replay."""

import argparse
from datetime import UTC, datetime

import torch

from ..paper_timing_cohort import DATASET_SHA256
from . import data, development, selection, study, train


def register():
    path = data.OUTPUT / "preregistration.json"
    if path.exists():
        return train.contract()
    protocol = "docs/math_dev/protocollo_encoder_temporale.md"
    data.OUTPUT.mkdir(exist_ok=True, parents=True)
    spec = dict(
        utc=datetime.now(UTC).isoformat(),
        protocol=protocol,
        protocol_sha256=data.digest(data.ROOT / protocol),
        corpus_sha256=DATASET_SHA256,
        folds=["fold1", "fold2"],
        fractional_ends=[0.25, 0.5, 0.75, 1],
        purge=200,
        seed=2026,
        epochs=18,
        batch=2048,
        architectures=["tcn", "gru"],
        losses=["original", "joint"],
        grids=[32, 64],
        lag=20,
        conditional_lags=[50, 100],
        tie_wei=1000,
        bootstrap_draws=5000,
    )
    study.store(path, spec)
    return spec


def verify_complete():
    lock = study.verify()
    receipt = study.read(data.OUTPUT / "historical/replay.json")
    if receipt["winner"] != lock["winner"] or receipt["freeze_sha256"] != data.digest(
        data.OUTPUT / "freeze.json"
    ):
        raise ValueError("Historical replay refers to a different candidate")
    study.check_files(receipt["sha256"])
    return lock["winner"], receipt["n"]


def run():
    reg = register()
    if not (data.OUTPUT / "freeze.json").exists():
        blocks = data.read_role("training")
        inputs = data.network_inputs(blocks)
        splits = data.folds(blocks)
        configs = [(arch, loss, 20) for arch in reg["architectures"] for loss in reg["losses"]]

        def fit_and_score(split, configs, with_reference):
            rows = splits[split][0]
            ref, labels = data.prefix_codebook(blocks, rows)
            models = []
            for arch, loss, lag in configs:
                train.fit_one(blocks, rows, inputs, ref, labels, split, arch, loss, lag)
                models.append(train.model_name(arch, loss, lag))
            study.assess(split, (["mlp"] if with_reference else []) + models)

        for split in reg["folds"]:
            fit_and_score(split, configs, True)
        gate = selection.select("gate")
        if gate["open"]:
            for split in reg["folds"]:
                fit_and_score(
                    split,
                    [(gate["arch"], gate["loss"], lag) for lag in reg["conditional_lags"]],
                    False,
                )
        nominee = selection.select("nominate")
        fit_and_score("development", [(nominee["arch"], nominee["loss"], nominee["lag"])], True)
        development.run()
        data.development_benchmark()
        study.freeze()
    study.historical()
    return verify_complete()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "verify"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(verify_complete() if args.stage == "verify" else run())
