"""Forward cross-fitting: a caller supplies a past prefix and a disjoint future fold."""

import numpy as np
import pandas as pd
import torch
from torch import nn


def _scale(x):
    sd, loc = torch.std_mean(x, dim=0, correction=0)
    return loc, torch.where(sd > 0, sd, 1)


def support(x_train, x_eval):
    """Univariate range and drift checks do not certify joint support in 74 dimensions."""
    x = torch.as_tensor(x_train, dtype=torch.float32)
    z = torch.as_tensor(x_eval, dtype=torch.float32)
    lo, hi = torch.aminmax(x, dim=0)
    loc, sd = _scale(x)
    return dict(
        n_train=len(x),
        n_eval=len(z),
        outside_fraction=((z < lo) | (z > hi)).any(1).float().mean().item(),
        clip_fraction=(((z - loc) / sd).abs() > 8).any(1).float().mean().item(),
        max_mean_shift_sd=((z.mean(0) - loc) / sd).abs().max().item(),
    )


def estimate(x_train, y_train, x_eval):
    """Fit two fixed moment specifications. Never use evaluation outcomes here.

    Return raw E[Y|F], E[Y²|F] without projecting incoherent results onto
    the feasible set. Report violations and transport error before interpreting.
    """
    torch.set_num_threads(2)
    x = torch.tensor(x_train, dtype=torch.float32)
    z = torch.tensor(x_eval, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.float32)
    if (
        x.ndim != 2
        or x.shape[1] != 74
        or z.ndim != 2
        or z.shape[1] != 74
        or y.shape != (len(x), 4)
        or not len(x)
        or not len(z)
        or not ((y >= 0) & (y <= 2)).all()
    ):
        raise ValueError("Expected 74 causal features and four fullness labels in [0,2]")
    loc, sd = _scale(x)
    for data in (x, z):
        data.sub_(loc).div_(sd).clamp_(-8, 8)
    # First and second moments around 1 avoid subtracting two large fitted levels.
    y.sub_(1)
    target = torch.cat((y, y.square()), dim=1)
    center = target.mean(0)
    target.sub_(center)

    def raw(prediction):
        m, s = np.split((prediction + center).double().numpy(), 2, axis=1)
        if not (np.isfinite(m).all() and np.isfinite(s).all()):
            raise ArithmeticError("Non-finite moment estimates")
        return 1 + m, 1 + 2 * m + s

    # Ridge with an unpenalized intercept. Accumulate in double within a memory bound.
    shift = x.mean(0)
    gram = torch.eye(x.shape[1], dtype=torch.float64) * (1e-3 * len(x))
    xy = torch.zeros(x.shape[1], 8, dtype=torch.float64)
    for batch, t in zip(x.split(32768), target.split(32768), strict=True):
        a = (batch - shift).double()
        gram.addmm_(a.T, a)
        xy.addmm_(a.T, t.double())
    ridge = raw((z - shift).double() @ torch.linalg.solve(gram, xy))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        net = nn.Sequential(nn.Linear(74, 64), nn.ReLU(), nn.Linear(64, 8))
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=1e-4)
        for _ in range(8):
            for ids in torch.randperm(len(x)).split(2048):
                loss = nn.functional.mse_loss(net(x[ids]), target[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            # Match both training moments exactly in aggregate, using the prefix only.
            adjustment = torch.cat([net(batch) for batch in x.split(8192)]).mean(0)
            mlp = raw(torch.cat([net(batch) for batch in z.split(8192)]) - adjustment)
    return {"ridge": ridge, "mlp": mlp}


def synthetic():
    """A bounded heteroskedastic law with both conditional moments exactly affine."""
    rng = np.random.default_rng(2026)
    x = rng.choice(np.array([-1, 1], dtype=np.float32), size=(100_200, 74))
    mean = 1 + x[:, :1] * np.array([0.25, 0.20, 0.15, 0.10])
    var = (1 + 0.4 * x[:, 1:2]) * np.array([0.12, 0.14, 0.16, 0.18])
    y = mean + np.sqrt(var) * rng.choice([-1, 1], size=var.shape)
    train, hold = slice(None, 80_000), slice(80_200, None)
    expected = var[hold].mean(0)
    rows = []
    for name, (mu, second) in estimate(x[train], y[train], x[hold]).items():
        predicted = second - mu**2
        np.testing.assert_allclose(predicted.mean(0), expected, atol=0.008)
        for h in range(4):
            rows.append(
                dict(
                    model=name,
                    horizon=h + 1,
                    n_train=len(y[train]),
                    n_eval=len(mu),
                    known=expected[h],
                    estimated=predicted[:, h].mean(),
                    rmse_variance=np.sqrt(np.mean((predicted[:, h] - var[hold, h]) ** 2)),
                    rmse_mean=np.sqrt(np.mean((mu[:, h] - mean[hold, h]) ** 2)),
                )
            )
    return pd.DataFrame(rows)
