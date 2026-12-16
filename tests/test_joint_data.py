"""Chronological and gradient contracts of the offline economic policy inputs."""

import numpy as np
import pytest
import torch

from experiments.math_exp.control_exp.joint_economic import data

prepared = pytest.mark.skipif(
    not (data.OUT / "manifest.json").exists(), reason="requires prepared local July cohort"
)


def test_current_tcn_recomputed_independently_at_each_step():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        model = data.encoders.TemporalEncoder("tcn", 20, 4, 74)
        x, z = torch.randn(4, 5, 20, 4), torch.randn(4, 5, 74)
    p = data.continuous(model, x, z)
    assert p.shape == (4, 5, 64)
    torch.testing.assert_close(p.sum(2), torch.ones(4, 5))
    x[:, 3:] *= -1
    z[:, 3:] *= -1
    changed = data.continuous(model, x, z)
    torch.testing.assert_close(changed[:, :3], p[:, :3], rtol=0, atol=0)
    assert not torch.equal(changed[:, 3:], p[:, 3:])
    changed[..., 0].mean().backward()
    grad = model.input.weight.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
    with pytest.raises(ValueError):
        data.continuous(model, x[:, :, 1:], z)


@prepared
def test_split_edges_and_suffixes_are_disjoint():
    a, b, c = [data.load(k)["origins"] for k in ("train", "validation", "test")]
    assert a[-1] + 5 < b[0] - 20 and b[-1] + 5 < c[0] - 20
    assert (len(a), len(b), len(c)) == (85447, 1188, 11928)
    for days in (3, 7, 13):
        short = data.load("train", days=days, stride=11)
        assert len(np.unique(short["day"])) == days
        np.testing.assert_array_equal(
            short["origins"], data.load("train", stride=11)["origins"][-len(short["day"]) :]
        )
    with pytest.raises(ValueError):
        data.load("validation", days=3)


@prepared
def test_overlapping_origins_refresh_the_same_parent_and_tcn_is_live():
    a = data.load("train")
    for field in ("weights", "history", "static", "fees", "gas"):
        np.testing.assert_array_equal(a[field][:5, 1:], a[field][1:6, :-1])
    net = data.encoder()
    x, z = a["history"][:4], a["static"][:4]
    with torch.no_grad():
        p = data.continuous(net, x, z)
        np.testing.assert_allclose(p, a["weights"][:4], atol=1e-6, rtol=0)
        net.head[-1].bias[0] += 1
        updated = data.continuous(net, x, z)
        assert (updated[:, :, 0] > p[:, :, 0]).all()
