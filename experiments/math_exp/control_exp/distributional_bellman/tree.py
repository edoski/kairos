"""Finite donor-prefix Bellman with the archived projected price convention.

At node n of depth d the tree integrates the price of stopping over the donors
in n. Subtracting that mass from both branches gives the equivalent recursion
D(n) = min(0, E[1_n (R_{d+1}-R_d)] + sum_child D(child)).
The root price has ratio one. The donor archive contains integer EIP-1559
prices. Only the conditional projection and its mixtures are floating point.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..paper_ml_features import future_fullness
from ..paper_ml_paths import fee_paths
from ..paper_timing_cohort import paper_origins
from ..paper_timing_policy import _next_fee


@dataclass
class PrefixTree:
    edges: np.ndarray
    counts: list
    increments: list
    enter_mass: list
    routes: tuple = ()

    @property
    def bins(self):
        return len(self.edges) + 1


def fit_edges(fullness, bins, partition):
    if bins < 2 or not np.all((0 <= fullness) & (fullness <= 2)):
        raise ValueError("Invalid training fullness or bin count")
    q = np.arange(1, bins) / bins
    if partition in ("uniform", "pooled32"):
        return 2 * q
    if partition == "quantile":
        # Identical donor values must always enter the same observed state.
        edges = np.unique(np.quantile(fullness, q))
        return edges[(edges > 0) & (edges < 2)]
    raise ValueError(f"Unknown partition {partition}")


def pooled_children(child, bins, nodes, minimum):
    """Greedily pool contiguous bins until each observed group reaches minimum donors."""
    counts = np.bincount(child, minlength=nodes * bins).reshape(nodes, bins)
    mapping = np.zeros_like(counts, dtype=np.int16)
    for i, children in enumerate(counts):
        start = 0
        while start < bins:
            total = np.cumsum(children[start:])
            complete = np.flatnonzero(total >= minimum)
            end = start + 1 + complete[0] if len(complete) else bins
            if children[end:].sum() < minimum:
                end = bins
            mapping[i, start:end] = start
            start = end
    return mapping


def aggregate_tree(fullness, relative, labels, edges, minimum=0):
    labels = np.asarray(labels, dtype=np.int64)
    totals = np.bincount(labels)
    if (
        relative.shape != (len(labels), 5)
        or fullness.shape != (len(labels), 4)
        or np.any(totals == 0)
        or not np.all(relative > 0)
        or not np.all(relative[:, 0] == 1)
    ):
        raise ValueError("Invalid donor archive")
    bins = len(edges) + 1
    digits = np.searchsorted(edges, fullness, side="right")
    codes = np.zeros(len(labels), dtype=np.int32)
    counts, increments, enter_mass, routes = [], [], [], []
    for depth in range(4):
        nodes = bins**depth
        group = labels * nodes + codes
        shape = (len(totals), nodes)
        counts.append(np.bincount(group, minlength=np.prod(shape)).reshape(shape))
        changes = relative[:, depth + 1] - relative[:, depth]
        sums = np.bincount(group, weights=changes, minlength=np.prod(shape)).reshape(shape)
        increments.append(sums / totals[:, None])
        enters = np.bincount(group, weights=relative[:, depth], minlength=np.prod(shape))
        enter_mass.append(enters.reshape(shape) / totals[:, None])
        digit = digits[:, depth]
        if minimum and depth < 3:
            mapping = pooled_children(codes * bins + digit, bins, nodes, minimum)
            routes.append(mapping)
            digit = mapping[codes, digit]
        codes = codes * bins + digit
    return PrefixTree(edges, counts, increments, enter_mass, tuple(routes))


def build_tree(blocks, labels, bins=8, partition="uniform"):
    train = paper_origins(blocks, "training")
    fullness = future_fullness(blocks, train)
    fees = fee_paths(blocks, train)
    return aggregate_tree(
        fullness,
        fees / fees[:, [0]],
        labels,
        fit_edges(fullness, bins, partition),
        minimum=32 if partition == "pooled32" else 0,
    )


def solve(levels, bins, enter_mass=None):
    """The input levels are row-specific masses of the one-step change in price."""
    stops = [None] * 4
    improvement = None
    for d in reversed(range(4)):
        delta = levels[d]
        if improvement is not None:
            delta = delta + improvement.reshape(len(delta), -1, bins).sum(axis=2)
        if enter_mass is None:
            stops[d] = delta >= 0
        else:
            # Same 16-ulp tolerance as the published finite-archive solver.
            # The callback only materializes costs close enough to a tie.
            nearby = (delta < 0) & (delta > -1e-12)
            stops[d] = delta >= 0
            if nearby.any():
                i, j = np.nonzero(nearby)
                stops[d][i, j] = delta[i, j] >= -16 * np.finfo(float).eps * enter_mass(d, i, j)
        improvement = np.where(stops[d], 0.0, delta)
    return stops, improvement[:, 0]


def replay(stops, support, bins, observe, routes=()):
    """Observe exactly one new digit for each survivor; never access its suffix."""
    n = len(stops[0])
    offset = np.ones(n, dtype=np.int8)
    fallback = np.zeros(n, dtype=np.int8)
    node = np.zeros(n, dtype=np.int32)
    live = np.arange(n)
    for d in range(4):
        live = live[~stops[d][live, node[live]]]
        offset[live] += 1
        if d == 3 or not len(live):
            break
        digit = observe(live, d + 1)
        if routes:
            digit = routes[d][node[live], digit].astype(np.int32)
        children = node[live] * bins
        supported = support[d + 1]
        rows = np.zeros_like(live) if len(supported) == 1 else live
        missing = ~supported[rows, children + digit]
        if missing.any():
            # A null event has no conditional law. Use the closest supported
            # sibling at this same parent, taking the smaller digit in a tie.
            available = supported[rows[missing, None], children[missing, None] + np.arange(bins)]
            if not np.all(available.any(axis=1)):
                raise ArithmeticError("Positive parent has no supported children")
            distances = np.abs(np.arange(bins) - digit[missing, None])
            digit[missing] = np.where(available, distances, bins + 1).argmin(axis=1)
            idx = live[missing]
            fallback[idx] = np.where(fallback[idx] == 0, d + 1, fallback[idx])
        node[live] = children + digit
    return offset, fallback


def evaluate_tree(blocks, rows, probabilities, tree):
    """Replay the hard-min tree for arbitrary origins and a fixed training library."""
    p = np.asarray(probabilities)
    if (
        p.shape != (len(rows), tree.counts[0].shape[0])
        or np.any(p < 0)
        or not np.allclose(p.sum(axis=1), 1.0, rtol=2e-6, atol=1e-12)
    ):
        raise ValueError("Expected normalized prototype probabilities for each origin")
    known, observe_all = observations(blocks, rows, tree.edges)
    batch = max(1, min(2048, 524288 // tree.bins**3))
    static_support = [c.sum(axis=0, keepdims=True) > 0 for c in tree.counts]
    frames = []
    for start in range(0, len(rows), batch):
        sl = slice(start, start + batch)
        prior = p[sl]
        support = static_support
        if np.any(prior == 0):
            support = [(prior > 0).astype(float) @ c > 0 for c in tree.counts]

        def mass(d, i, j, prior=prior):
            return np.einsum("ic,ic->i", prior[i], tree.enter_mass[d][:, j].T)

        stops, gain = solve([prior @ inc for inc in tree.increments], tree.bins, mass)
        offset, fallback = replay(
            stops,
            support,
            tree.bins,
            lambda live, d, start=start: observe_all(start + live, d),
            tree.routes,
        )
        frames.append(
            pd.DataFrame(
                dict(offset=offset, expected_wei=known[sl] * (1 + gain), fallback_depth=fallback)
            )
        )
    return pd.concat(frames, ignore_index=True)


def observations(blocks, rows, edges):
    base, used, limit = (
        blocks[c].to_numpy() for c in ("base_fee_per_gas", "gas_used", "gas_limit")
    )
    known = next_price(base[rows], used[rows], limit[rows])

    def observe(live, depth):
        head = rows[live] + depth
        return np.searchsorted(edges, 2 * (used[head] / limit[head]), side="right")

    return known, observe


def next_price(base, used, limit):
    """Integer update with an overflow-safe slow path, including odd gas limits."""
    if np.any(limit < 2) or np.any(base < 1) or np.any(used < 0) or np.any(used > limit):
        raise ValueError("Invalid block header")
    if int(base.max()) * int(limit.max()) > np.iinfo(np.int64).max:
        return np.asarray(_next_fee(base.astype(object), used, limit), dtype=np.int64)
    return _next_fee(base, used, limit)
