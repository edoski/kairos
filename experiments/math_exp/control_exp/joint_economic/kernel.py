"""Differentiable policy evaluation on the original integer price lattice."""

import numpy as np
import torch

from ..end_to_end import bellman
from ..full_control import solver
from .policy import CFG, UNIT, suffix_mean


def curve():
    return bellman.read_config(bellman.PILOT / "phase7_3/critical_candidate_models.json")["models"][
        "priority_log"
    ]


class Law:
    def __init__(self, kernel, tips, m, fit, dtype):
        self.mu = torch.as_tensor(kernel["prob"].transpose(1, 0, 2).copy(), dtype=dtype)
        self.used, self.limit = kernel["used"], kernel["limit"]
        p = bellman.inclusion(tips, 0, 0, 0, fit)
        self.hit = torch.as_tensor((self.used[:, None] >= bellman.L) * p, dtype=dtype)
        self.survive = torch.cat((torch.ones_like(self.hit[:, :1]), 1 - self.hit), -1)
        self.bids = torch.as_tensor(tips / UNIT, dtype=dtype)
        self.m = m / UNIT

    def scores(self, grid, child_grid=None, previous=None):
        """Expected action costs given V at each (state, price node, live tip)."""
        price = torch.as_tensor(grid / UNIT, dtype=self.mu.dtype)
        # Inclusion uses the known fee. Continuation uses the very same mark,
        # its conditional survival and the price reached on that mark.
        pay = (self.mu.sum(-1).T @ self.hit)[:, None] * (price[:, None] + self.bids)
        if previous is None:
            cont = (self.mu.sum(-1).T @ self.survive)[:, None] * self.m
            cont = cont.expand(-1, len(grid), -1)
        else:
            nxt = bellman._next_fee(grid[None], self.used[:, None], self.limit[:, None])
            hi, w = bellman.linear_pair(child_grid, nxt)
            w = torch.as_tensor(w[:, :, None], dtype=self.mu.dtype)
            child = previous.permute(1, 0, 2).reshape(len(child_grid), -1)
            mix = torch.lerp(child[hi - 1], child[hi], w)
            marks, states, _ = self.mu.shape
            mix = mix.view(marks, len(grid), states, -1).transpose(1, 2)
            cond = torch.bmm(self.mu, mix.flatten(2)).view(marks, states, len(grid), -1)
            cont = (cond * self.survive[:, None, None]).sum(0)
        return torch.cat((cont[..., :1], pay + cont[..., 1:]), -1)


def features(price, state, band, step, dtype):
    fee = torch.as_tensor(price / UNIT, dtype=dtype)
    state = torch.as_tensor(state, dtype=torch.long)
    fee, state = torch.broadcast_tensors(fee, state)
    return fee, state, torch.full_like(state, int(band)), torch.full_like(state, step)


def tables(law, band, prices, cells, net=None, temp=1.0, hard=False, root_only=False):
    """Interpolate costs before choosing at observed states, values inside the tree."""
    grids = bellman.price_grids(prices, 1 / 32)
    previous = child_grid = None
    result = []
    for t in reversed(range(5)):
        grid = grids[4 - t]
        scores = law.scores(grid, child_grid, previous)
        if not root_only or t == 0:
            s = cells[:, t]
            hi, w = bellman.linear_pair(grid, prices[:, t])
            weight = torch.as_tensor(w[:, None], dtype=law.mu.dtype)
            selected = torch.lerp(scores[s, hi - 1], scores[s, hi], weight)
            if net is not None:
                z = net(*features(prices[:, t], s, band, t, law.mu.dtype))
                selected = suffix_mean(z, selected, temp, hard)
            result.append(selected)
        if t:
            if net is None:
                previous = scores.flip(-1).cummin(-1).values.flip(-1)
            else:
                ids = np.arange(len(scores))[:, None]
                z = net(*features(grid, ids, band, t, law.mu.dtype))
                previous = suffix_mean(z, scores, temp, hard)
            child_grid = grid
    return torch.stack(result[::-1], 1)


@torch.no_grad()
def audit(market, d, tips, m, net, temp, dest):
    """Full numerical parity, value gaps and action margins on Bellman paths."""
    from .policy import paths

    b, s, p = (d[k].astype("i8") for k in ("bands", "states", "fees"))
    fit = curve()
    ref = solver.action_scores(market, b, s, p, tips, m, fit)
    expected = bellman.choose_paths(ref, tips)
    rebuilt, hard, soft = (np.empty_like(ref) for _ in range(3))
    policy_logits = torch.empty(ref.shape, dtype=torch.float64)
    for j in np.unique(b):
        loc = b == j
        law = Law(market["kernels"][j], tips, m, fit, torch.float64)
        args = law, j, p[loc], s[loc]
        rebuilt[loc] = tables(*args).numpy() * UNIT
        hard[loc] = tables(*args, net, temp, True).numpy() * UNIT
        soft[loc] = tables(*args, net, temp).numpy() * UNIT
        for t in range(5):
            policy_logits[loc, t] = net(*features(p[loc, t], s[loc, t], j, t, torch.float64))
    tol = CFG["tolerance_wei"]
    err = np.abs(rebuilt - ref).max()
    assert err <= tol, err
    np.testing.assert_array_equal(bellman.choose_paths(rebuilt, tips), expected)
    optimal = np.minimum.accumulate(ref[..., ::-1], axis=-1)[..., ::-1]
    gap = hard - optimal
    assert np.isfinite(gap).all() and np.isfinite(soft).all()
    assert min(gap.min(), (soft - optimal).min()) >= -tol
    lower = np.column_stack(
        (np.zeros(len(b), int), np.searchsorted(np.r_[-1, tips], expected[:, :-1]))
    )
    invalid = np.arange(len(tips) + 1) < lower[..., None]
    admissible = np.where(invalid, np.inf, ref)
    order = np.partition(admissible, 1, axis=-1)
    margin = order[:, :, 1] - order[:, :, 0]
    choice = policy_logits.masked_fill(torch.from_numpy(invalid), -torch.inf).argmax(-1).numpy()
    agree = np.r_[-1, tips][choice] == expected
    near = margin <= np.quantile(margin[np.isfinite(margin)], 0.1)
    local_gap = np.take_along_axis(gap, lower[..., None], axis=-1)[..., 0]
    own = paths(policy_logits, tips)
    np.savez_compressed(
        dest.with_suffix(".npz"),
        origins=d["origins"],
        margin=margin,
        agree=agree,
        gap=local_gap,
        near=near,
        a=expected,
        bk=own,
        optimal=optimal[:, 0, 0],
        soft=soft[:, 0, 0],
        hard=hard[:, 0, 0],
    )
    return dict(
        n=len(p),
        action_values=ref.size,
        max_score_error_wei=float(err),
        min_gap_all_floors_wei=float(gap.min()),
        hard_gap_wei=float(gap[:, 0, 0].mean()),
        soft_gap_wei=float((soft - optimal)[:, 0, 0].mean()),
        mean_optimum_wei=float(optimal[:, 0, 0].mean()),
        hard_minus_soft_wei=float((hard - soft)[:, 0, 0].mean()),
        common_state_agreement=float(agree.mean()),
        path_agreement=float((own == expected).all(1).mean()),
        contested_slots=int(near.sum()),
        contested_margin_max_wei=float(margin[near].max()),
        contested_agreement=float(agree[near].mean()),
        contested_value_gap_wei=float(local_gap[near].mean()),
    )
