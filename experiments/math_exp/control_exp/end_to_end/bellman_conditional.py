"""Secondary conditional-log inclusion with marked transitions of the frozen sequential kernel."""

from functools import partial

import numpy as np
from scipy.sparse import csr_matrix

from ..distributional_bellman.sequential import states
from ..paper_timing_policy import _next_fee
from .bellman import K, L, inclusion, linear_pair, price_grids, values


def _action_costs(
    b,
    x,
    nxt,
    observed_state=None,
    *,
    mass,
    used,
    fullness,
    tips,
    curve,
    penalty,
    projected,
    previous_grid,
):
    width = (len(mass), len(nxt)) if observed_state is None else (len(nxt),)
    wait = np.zeros(width)
    cost = np.zeros((*width, len(tips)))
    if projected is not None:
        hi, w = linear_pair(previous_grid, nxt)
    for m, xp in enumerate(fullness):
        pi = inclusion(tips, b[:, None], x[..., None], xp, curve) if used[m] >= L else 0
        if observed_state is None:
            weight = mass[:, m, None]
        else:
            weight = mass[observed_state, m]
        if projected is None:
            future_c = weight * penalty
            future_u = future_c[..., None]
        else:
            state = slice(None) if observed_state is None else observed_state
            prev = projected[m]
            expected = prev[state, hi - 1] * (1 - w[:, None]) + prev[state, hi] * w[:, None]
            future_c, future_u = expected[..., 0], expected[..., 1:]
        wait += future_c
        cost += weight[..., None] * pi * (nxt[:, None] + tips) + (1 - pi) * future_u
    return wait, cost


def conditional_scores(base, gas, limit, signals, model, tips, penalty, curve, fine):
    payable = _next_fee(base, gas, limit)
    bands = np.searchsorted(model["price_cuts"], payable[:, 0])
    scores = np.empty((*base.shape, len(tips) + 1))
    for band in np.unique(bands):
        mask = bands == band
        kernel = model["kernels"][band]
        used, limits = kernel["used"], kernel["limit"]
        fullness = 2 * used / limits
        distribution = kernel["prob"]
        transition = [csr_matrix(distribution[:, m, :]) for m in range(len(used))]
        mass = distribution.sum(axis=2)
        lookup = states(signals[mask].reshape(-1, 2), kernel["cuts1"], kernel["cuts2"]).reshape(
            -1, K
        )
        grids = price_grids(base[mask], 1 / 64 if fine else 1 / 32)
        # An edge determines both the next forecast cell and the fullness observed there.
        projected = None
        for k, grid in enumerate(grids, 1):
            action_costs = partial(
                _action_costs,
                mass=mass,
                used=used,
                fullness=fullness,
                tips=tips,
                curve=curve,
                penalty=penalty,
                projected=projected,
                previous_grid=grids[k - 2] if k > 1 else None,
            )
            col = K - k
            b = base[mask, col]
            x = 2 * gas[mask, col] / limit[mask, col]
            wait, cost = action_costs(b, x, payable[mask, col], lookup[:, col])
            scores[mask, col] = np.concatenate((wait[:, None], cost), axis=1)
            if k < K:
                updated = []
                for m, xp in enumerate(fullness):
                    nxt = _next_fee(grid, used[m], limits[m])
                    wait, cost = action_costs(grid, xp, nxt)
                    v = values(wait, cost)
                    updated.append((transition[m] @ v.reshape(len(v), -1)).reshape(v.shape))
                projected = updated
    return scores
