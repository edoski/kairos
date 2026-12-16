"""Train a bounded density ratio. The controller and the history tape stay frozen."""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as nn

from ..end_to_end import bellman as b
from ..full_control import replay
from .data import CFG, history_table


def reweight(p, weights, theta):
    # The denominator is >= exp(-2). Missing bins stay missing. Exact identity at zero.
    change = torch.expm1(2 * torch.tanh(weights @ theta))
    return p + p * (1 - p) * change / (1 + p * change)


def solve(panel, theta, idx=slice(None)):
    prior = torch.as_tensor(panel.prob[idx])
    p = reweight(prior, torch.as_tensor(panel.weights[idx]), theta)
    scores = torch.as_tensor(panel.base[idx]) + (p - prior).unsqueeze(-1) * torch.as_tensor(
        panel.slope[idx]
    )
    return p, scores


def soft_cost(scores, fees, tips, hazard, penalty, temperature):
    """Integrate all survivor histories. State axes are submit slot and previous tip."""
    n, k, _ = scores.shape
    waiting = scores.new_ones(n)
    pending = None
    paid = scores.new_zeros(n)
    lower = torch.arange(len(tips))
    invalid = lower[:, None] > lower[None, :]
    for j in range(k):
        logits = -scores[:, j] / temperature
        new = waiting[:, None] * logits.softmax(-1)
        waiting = new[:, 0]
        attempt = new[:, None, 1:]
        if pending is not None:
            # Each pending row has its own minimum admissible bid.
            policy = logits[:, None, 1:].masked_fill(invalid, -torch.inf).softmax(-1)
            attempt = torch.cat((pending @ policy, attempt), dim=1)
        hit = attempt * hazard[:, j, : j + 1]
        paid = paid + (hit.sum(1) * (fees[:, j, None] + tips)).sum(-1)
        pending = attempt - hit
    return paid + (waiting + pending.sum((1, 2))) * penalty


def gradient_check():
    """Two steps, two bids, gas-stress groups and a distinct external hit model."""

    def tensor(x):
        return torch.tensor(x, dtype=torch.float64)

    def loss(theta):
        p = tensor([[0.6, 0.3]])
        w = tensor([[[0.25, 0.75], [0.7, 0.3]]])
        base = tensor([[[8, 7.9, 8.2], [15.0, 10.0, 10.5]]])
        slope = tensor([[[4.0, 1.0, 0.2], [0.0, 0.0, 0.0]]])
        scores = base + (reweight(p, w, theta) - p).unsqueeze(-1) * slope
        return soft_cost(
            scores,
            tensor([[4.0, 7.0]]),
            tensor([0.0, 3.0]),
            tensor([[[[0.25, 0.7], [0.0, 0.0]], [[0.35, 0.9], [0.3, 0.8]]]]),
            15.0,
            0.8,
        ).mean()

    theta = tensor([0.0, 0.0]).requires_grad_()
    loss(theta).backward()
    eps = 1e-5
    with torch.no_grad():
        diff = torch.stack(
            [
                (loss(theta + u) - loss(theta - u)) / (2 * eps)
                for u in torch.eye(2, dtype=theta.dtype) * eps
            ]
        )
        torch.testing.assert_close(theta.grad, diff, rtol=1e-6, atol=1e-9)
        assert theta.grad.norm() > 1e-6 and loss(theta - 0.01 * theta.grad) < loss(theta)
    return dict(
        analytic=theta.grad.tolist(),
        finite_difference=diff.tolist(),
        max_error=float(abs(theta.grad - diff).max()),
        epsilon=eps,
    )


def hard(panel, theta, tips, penalty, env, common, blocks):
    with torch.no_grad():
        p, scores = solve(panel, theta)
        plan = b.choose_paths(scores.numpy(), tips)
        frame = replay.score(env, panel.h, common.loc[panel.h], blocks, plan, penalty, "candidate")
        return dict(
            j=frame.objective.mean(),
            fee=frame.paid.sum() / frame.inclusion.sum(),
            inclusion=frame.inclusion.mean(),
            wait=frame.mass_steps.sum() / frame.inclusion.sum(),
            bce=float(nn.binary_cross_entropy(p, torch.as_tensor(panel.label))),
            shift=float((p - torch.as_tensor(panel.prob)).abs().mean()),
        )


def smoke(panel, tips, penalty, env, common, blocks):
    check = gradient_check()
    theta = torch.zeros(64, dtype=torch.float64, requires_grad=True)
    sl = slice(0, 32)
    p, scores = solve(panel, theta, sl)
    np.testing.assert_array_equal(scores.detach(), panel.base[sl])
    h = panel.h[sl]
    hazards = history_table(env, h, tips)
    plan = b.choose_paths(scores.detach().numpy(), tips)
    reference = replay.score(env, h, common.loc[h], blocks, plan, penalty, "smoke")
    args = [torch.as_tensor(x) for x in (panel.fees[sl], tips, hazards)]
    # Force the recorded hard path through the same differentiable accounting.
    chosen = np.searchsorted(tips, plan) + 1
    chosen[plan < 0] = 0
    forced = torch.full_like(scores, 1e6)
    forced.scatter_(2, torch.as_tensor(chosen[..., None]), 0.0)
    via_soft = soft_cost(forced, *args, penalty, 1.0).numpy() / 1e9
    np.testing.assert_allclose(via_soft, reference.objective, atol=1e-13, rtol=0)
    cost = soft_cost(scores, *args, penalty, CFG["temperature_wei"]).mean() / 1e9
    cost.backward()
    grad = theta.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
    direction = grad / grad.norm()

    def probe(t):
        return (
            soft_cost(solve(panel, t, sl)[1], *args, penalty, CFG["temperature_wei"]).mean() / 1e9
        )

    eps = 1e-4
    with torch.no_grad():
        fd = (probe(theta + eps * direction) - probe(theta - eps * direction)) / (2 * eps)
        torch.testing.assert_close(fd, grad.norm(), rtol=1e-4, atol=1e-10)
    return dict(
        two_steps=check,
        gradient_norm=float(grad.norm()),
        directional_fd=float(fd),
        history_gap=float(np.max(abs(via_soft - reference.objective))),
        soft=float(cost.detach()),
        hard=reference.objective.mean(),
    )


def train(out, train, valid, tips, penalty, env, common, blocks):
    h = train.h
    evaluator = torch.as_tensor(history_table(env, h, tips))
    q = torch.as_tensor(tips)
    fees = torch.as_tensor(train.fees)
    y = torch.as_tensor(train.label)
    records, steps, selected = [], [], {}
    for seed in CFG["seeds"]:
        for arm in ("predictive", "economic"):
            name = arm if seed == CFG["seeds"][0] else f"{arm}_{seed}"
            generator = np.random.default_rng(seed)
            theta = torch.zeros(64, dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([theta], lr=CFG["lr"])
            best = np.inf
            path = out / f"{name}.pt"
            for epoch in range(1, CFG["epochs"] + 1):
                batch = CFG["batch"]
                starts = [
                    0,
                    *range(int(generator.integers(batch // 2, batch + 1)), len(h), batch),
                    len(h),
                ]
                for left, right in zip(starts[:-1], starts[1:], strict=True):
                    idx = slice(left, right)
                    p, scores = solve(train, theta, idx)
                    bce = nn.binary_cross_entropy(p, y[idx])
                    soft = (
                        soft_cost(
                            scores, fees[idx], q, evaluator[idx], penalty, CFG["temperature_wei"]
                        ).mean()
                        / 1e9
                    )
                    loss = soft if arm == "economic" else bce
                    opt.zero_grad()
                    loss.backward()
                    if not torch.isfinite(theta.grad).all() or not torch.isfinite(loss):
                        raise ArithmeticError("Non-finite objective or gradient")
                    before = theta.detach().clone()
                    opt.step()
                    steps.append(
                        dict(
                            policy=name,
                            epoch=epoch,
                            first=h[left],
                            last=h[right - 1],
                            bce=float(bce.detach()),
                            soft_gwei=float(soft.detach()),
                            grad_norm=float(theta.grad.norm()),
                            step_norm=float((theta.detach() - before).norm()),
                        )
                    )
                assert theta.detach().norm() > 0
                val = hard(valid, theta, tips, penalty, env, common, blocks)
                with torch.no_grad():
                    _, table = solve(train, theta)
                    soft = float(
                        soft_cost(table, fees, q, evaluator, penalty, CFG["temperature_wei"]).mean()
                        / 1e9
                    )
                    hard_j = hard(train, theta, tips, penalty, env, common, blocks)["j"]
                records.append(
                    dict(
                        policy=name,
                        epoch=epoch,
                        norm=float(theta.detach().norm()),
                        train_soft=soft,
                        train_hard=hard_j,
                        soft_minus_hard=soft - hard_j,
                        **val,
                    )
                )
                if val["j"] < best:
                    best = val["j"]
                    selected[name] = epoch
                    torch.save(
                        dict(
                            theta=theta.detach(),
                            seed=seed,
                            arm=arm,
                            epoch=epoch,
                            validation_j=float(best),
                        ),
                        path,
                    )
                elif epoch - selected[name] >= CFG["patience"]:
                    break
            print(name, selected[name], best, flush=True)
    pd.DataFrame(records).to_csv(out / "epochs.csv", index=False)
    pd.DataFrame(steps).to_csv(out / "gradients.csv", index=False)
    return selected
