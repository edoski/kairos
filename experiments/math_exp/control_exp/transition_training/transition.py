"""Marked empirical law and an independent parity check in wei/gas."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from ..end_to_end import bellman as b


@dataclass(frozen=True)
class Outcome:
    # Each nonzero (s, s') carries mass conditional on its source. Column 0 is wait.
    weight: csr_matrix
    gas: int
    limit: int
    tip: np.ndarray
    hit: np.ndarray

    def child_fee(self, base):
        return b._next_fee(base, self.gas, self.limit)

    def cost(self, base, continuation):
        fee = base[None, :, None] + np.maximum(self.tip, 0)
        return self.hit * fee + (1 - self.hit) * continuation


def outcomes(kernel, tips, curve):
    """Vectorized over all states and offers. A miss continues in the same tip column."""
    p = b.inclusion(tips, 0, 0, 0, curve)
    mu = kernel["prob"]
    if (
        curve["features"] != ["log_q"]
        or np.any(mu < 0)
        or not np.allclose(mu.sum(axis=(1, 2)), 1, atol=2e-13, rtol=0)
    ):
        raise ValueError("Invalid empirical kernel or inclusion law")
    for m, (gas, limit) in enumerate(zip(kernel["used"], kernel["limit"], strict=True)):
        if not 0 <= gas <= limit or limit < 2:
            raise ValueError("Invalid gas mark")
        yield Outcome(
            csr_matrix(mu[:, m, :]), gas, limit, np.r_[-1, tips], np.r_[0.0, p * (gas >= b.L)]
        )


def parity_scores(model, bands, states, fees, tips, penalty, curve):
    """Integrate both branches edge by edge, independently of seq_scores."""
    scores = np.empty((*fees.shape, len(tips) + 1))
    for band in np.unique(bands):
        selected = bands == band
        edges = list(outcomes(model["kernels"][band], tips, curve))
        n = edges[0].weight.shape[0]
        grids = b.price_grids(fees[selected], 1 / 32)
        previous = None
        for depth, grid in enumerate(grids):
            table = np.zeros((n, len(grid), len(tips) + 1))
            for edge in edges:
                if previous is None:
                    child = np.full_like(table, penalty)
                else:
                    idx, w = b.linear_pair(grids[depth - 1], edge.child_fee(grid))
                    child = previous[:, idx - 1] * (1 - w[:, None]) + previous[:, idx] * w[:, None]
                joint = edge.cost(grid, child)
                table += (edge.weight @ joint.reshape(n, -1)).reshape(table.shape)
            previous = b.values(table[..., 0], table[..., 1:])
            col = b.K - 1 - depth
            src = states[selected, col]
            idx, w = b.linear_pair(grid, fees[selected, col])
            scores[selected, col] = (
                table[src, idx - 1] * (1 - w[:, None]) + table[src, idx] * w[:, None]
            )
    return scores


def conditional_roots(kernel):
    """Auxiliary sources have no incoming edges. All descendants use the original rows."""
    mu = kernel["prob"]
    n, m, _ = mu.shape
    high = 2 * kernel["used"] >= kernel["limit"]
    prior = mu[:, high].sum(axis=(1, 2)).clip(0, 1)
    # Condition on the less probable group. Its complement then has mass >= 1/2.
    rare_high = prior <= 0.5
    rare = mu * (high[None, :, None] == rare_high[:, None, None])
    mass = rare.sum(axis=(1, 2), keepdims=True)
    joint = np.zeros((2 * n, m, 2 * n))
    joint[:n, :, :n] = mu
    joint[n:, :, :n] = np.divide(rare, mass, out=mu.copy(), where=mass > 0)
    # No support in a group -> immutable law, even under rounding.
    prior = np.where(mass.ravel() > 0, prior, np.where(rare_high, 0.0, 1.0))
    return dict(prob=joint, used=kernel["used"], limit=kernel["limit"]), prior


def basis(model, bands, states, fees, tips, penalty, curve):
    """Exact affine action values in the mass of the high group, before minimization."""
    from ..full_control import solver

    baseline = np.empty((*states.shape, len(tips) + 1))
    slope = np.empty_like(baseline)
    prob = np.empty(states.shape)
    for band in np.unique(bands):
        select = bands == band
        aug, prior = conditional_roots(model["kernels"][band])
        ids = states[select]
        p = prior[ids]
        # One band at a time limits peak storage. Identical price knots for both calls.
        both = solver.action_scores(
            dict(price_cuts=np.array([]), kernels=[aug]),
            np.zeros(2 * len(ids), dtype=int),
            np.concatenate((ids, ids + len(prior))),
            np.tile(fees[select], (2, 1)),
            tips,
            penalty,
            curve,
        )
        base, rare = np.split(both, 2)
        baseline[select] = base
        prob[select] = p
        slope[select] = (rare - base) / np.where(p <= 0.5, 1 - p, -p)[..., None]
    return baseline, slope, prob
