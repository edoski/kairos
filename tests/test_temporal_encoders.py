"""Causality, dependence and reproducibility checks for the temporal prototype encoders."""

import numpy as np
import pytest
import torch

from experiments.math_exp.control_exp.temporal_bellman.encoders import (
    CausalResidual,
    TemporalEncoder,
    donor_variograms,
    fit_encoder,
    predict_encoder,
)


def test_dilated_convolution_is_causal_at_every_token():
    torch.manual_seed(1)
    layer = CausalResidual(7, 4)
    x = torch.randn(4, 13, 7)
    truncated = x.clone()
    truncated[:, 8:] = 999
    torch.testing.assert_close(layer(x)[:, :8], layer(truncated)[:, :8])
    torch.testing.assert_close(layer(x)[:, -1], layer(x, last=True))


@pytest.mark.parametrize("lag", [20, 50, 100])
def test_tcn_consumes_all_observed_blocks_including_oldest(lag):
    model = TemporalEncoder("tcn", lag, 2, 1)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.1)
    x = torch.ones(1, lag, 2, requires_grad=True)
    model(x, torch.ones(1, 1))[0, 0].backward()
    assert torch.all(x.grad > 0)


def test_variogram_detects_joint_change_with_identical_marginals():
    # 32 components contain equal first two horizons and 32 anti-correlated ones.
    template = np.array([[0, 0, 0, 0], [2, 2, 2, 2], [0, 2, 0, 2], [2, 0, 2, 0]])
    targets = np.tile(template, (32, 1))
    groups = np.repeat(np.arange(64), 2)
    moments = donor_variograms(targets, groups)
    np.testing.assert_array_equal(targets[groups == 0].mean(0), targets[groups == 1].mean(0))
    assert moments[0, 0] == 0
    assert np.isclose(moments[1, 0], np.sqrt(2))


@pytest.mark.parametrize(("arch", "loss"), [("tcn", "original"), ("gru", "joint")])
def test_checkpoint_resume_and_suffix_invariance(tmp_path, arch, loss):
    rng = np.random.default_rng(16)
    seq = rng.normal(size=(175, 9)).astype("f4")
    static = rng.normal(size=(175, 10)).astype("f4")
    rows = np.arange(19, 147)
    y = rng.uniform(0, 2, size=(len(rows), 4))
    labels = np.tile(np.arange(64), 2)
    variogram = donor_variograms(y, labels)
    args = seq, static, rows, y, labels, variogram
    cfg = dict(arch=arch, loss=loss, batch=32, device="cpu")
    full, resumed = tmp_path / "full.pt", tmp_path / "resumed.pt"
    fit_encoder(*args, full, epochs=2, **cfg)
    fit_encoder(*args, resumed, epochs=1, **cfg)
    fit_encoder(*args, resumed, epochs=2, **cfg)
    eval_rows = np.arange(148, 153)
    p = predict_encoder(seq, static, eval_rows, full, device="cpu")
    restored = predict_encoder(seq, static, eval_rows, resumed, device="cpu")
    np.testing.assert_array_equal(p, restored)
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
    # Mutating all observations after parent 152 must leave every earlier forecast identical.
    seq[153:], static[153:] = 888, -888
    np.testing.assert_array_equal(p, predict_encoder(seq, static, eval_rows, full, device="cpu"))
    changed = y.copy()
    changed[0] = 0
    with pytest.raises(ValueError, match="does not match"):
        fit_encoder(seq, static, rows, changed, labels, variogram, full, epochs=2, **cfg)
