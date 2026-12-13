"""Resuming a research fit uses the identical update sequence of an uninterrupted run."""

import json

import numpy as np
import pytest
import torch

from experiments.math_exp.control_exp.epoch_history import data, train


@pytest.mark.parametrize("arch", ["mlp", "activity"])
def test_resume_preserves_optimizer_shuffle_and_weights(tmp_path, monkeypatch, arch):
    rng = np.random.default_rng(42)
    n = 67
    features = {
        "rows": np.arange(19, 19 + n),
        "static": rng.normal(size=(n + 20, 74)).astype("f4"),
        "sequence": rng.normal(size=(n + 20, 4)).astype("f4"),
        "targets": rng.uniform(0, 2, size=(n, 4)),
        "labels": rng.integers(64, size=n),
    }
    monkeypatch.setattr(data, "get_training", lambda window: features)
    monkeypatch.setattr(train, "EPOCHS", (1, 3))
    monkeypatch.setattr(train, "BATCH", 32)
    uninterrupted, resumed = (tmp_path / name for name in ("uninterrupted", "resumed"))
    for dest in (uninterrupted, resumed):
        manifest = dest / "data/full/manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({"fixture": "resume"}))
    monkeypatch.setattr(train, "OUT", uninterrupted)
    train.train("full", arch, 5)
    monkeypatch.setattr(train, "OUT", resumed)
    original_save = train.save

    def interrupt_after_first_epoch(path, state):
        original_save(path, state)
        if state["epoch"] == 1 and path.name == "latest.pt":
            raise InterruptedError("simulated stop")

    with monkeypatch.context() as patch:
        patch.setattr(train, "save", interrupt_after_first_epoch)
        with pytest.raises(InterruptedError, match="simulated stop"):
            train.train("full", arch, 5)
    train.train("full", arch, 5)
    path = f"full/{arch}/s5/e003.pt"
    a, b = [torch.load(dest / path, weights_only=True) for dest in (uninterrupted, resumed)]
    for key in ["model", "optimizer", "shuffle", "torch_rng", "stats"]:
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    assert a["updates"] == b["updates"] == 9
    assert [row["loss"] for row in a["history"]] == [row["loss"] for row in b["history"]]
