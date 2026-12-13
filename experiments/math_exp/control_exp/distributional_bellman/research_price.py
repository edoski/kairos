"""Re-observe the absolute fee band inside every branch of the joint Bellman law."""

from functools import lru_cache

import numpy as np
import pandas as pd

from ..paper_timing_policy import _next_fee
from .combination import immediate
from .sequential import states


def fit_price(blocks, rows, x):
    if len(x) != len(rows) + 1 or np.any(np.diff(rows) != 1):
        raise ValueError("Expected adjacent source and successor states")
    cuts1 = np.quantile(x[:-1, 0], np.arange(1, 32) / 32)
    groups = np.searchsorted(cuts1, x[:-1, 0])
    cuts2 = np.stack([np.quantile(x[:-1, 1][groups == j], [0.25, 0.5, 0.75]) for j in range(32)])
    state = states(x, cuts1, cuts2)
    prices = immediate(blocks, rows)
    # First integer fee belonging to the band on the right, including quantile ties.
    edges = np.floor(np.quantile(prices, [0.25, 0.5, 0.75])).astype("i8") + 1
    band = np.searchsorted(edges, prices, side="right")
    gas, limit = (blocks[c].to_numpy()[rows + 1] for c in ("gas_used", "gas_limit"))
    fullness = 2 * (gas / limit)
    mark = np.minimum((fullness * 8).astype(int), 15)
    idx = []
    for m in range(16):
        ix = np.flatnonzero(mark == m)
        idx.append(ix[np.abs(fullness[ix] - fullness[ix].mean()).argmin()])
    size = 128
    key = ((band * size + state[:-1]) * 16 + mark) * size + state[1:]
    counts = np.bincount(key, minlength=4 * size * 16 * size).reshape(4, size, 16, size)
    count = counts.sum(axis=(2, 3))
    if (count == 0).any():
        raise ValueError("Missing state-price training support for dynamic kernel")
    return dict(
        cuts1=cuts1,
        cuts2=cuts2,
        edges=edges,
        used=gas[idx],
        limit=limit[idx],
        prob=counts / count[:, :, None, None],
        counts=count,
    )


def preimage(cuts, gas, limit):
    """First integer b for which the monotone EIP-1559 update reaches each cut."""
    target = int(limit) // 2
    numerator = 8 * target + int(gas) - target
    # Object arithmetic also covers prices above the int64 multiplication threshold.
    start = np.maximum(1, (cuts.astype(object) * (8 * target)) // numerator)
    while True:
        below = _next_fee(start, int(gas), int(limit)) < cuts
        if not np.any(below):
            break
        start[below] += 1
    while True:
        above = (start > 1) & (_next_fee(start - 1, int(gas), int(limit)) >= cuts)
        if not np.any(above):
            break
        start[above] -= 1
    return np.asarray(start, dtype="i8")


def price_tables(model, refresh):
    """Partition integer prices at all reachable regime changes; certify stop signs later."""
    p, gas, limit, bands = (model[k] for k in ("prob", "used", "limit", "edges"))
    factor = 1 + (gas - limit // 2) / (8 * (limit // 2))
    bounds = np.array([], dtype="i8")
    values = np.ones((1, p.shape[1]))
    tables = {}
    for k in range(2, 6):
        if refresh and len(bounds):
            bounds_next = np.unique(
                np.concatenate(
                    [bands, *(preimage(bounds, g, lim) for g, lim in zip(gas, limit, strict=True))]
                )
            )
            bounds_next = bounds_next[bounds_next > 1]
        else:
            bounds_next = bands
        left = np.r_[1, bounds_next]
        region = np.searchsorted(bands, left, side="right")
        wait = np.zeros((len(left), p.shape[1]))
        for r in range(len(bands) + 1):
            ix = np.flatnonzero(region == r)
            for m, (g, lim, f) in enumerate(zip(gas, limit, factor, strict=True)):
                child = (
                    np.asarray(_next_fee(left[ix].astype(object), int(g), int(lim)), dtype="i8")
                    if refresh
                    else left[ix]
                )
                cells = np.searchsorted(bounds, child, side="right")
                wait[ix] += f * (values[cells] @ p[r, :, m, :].T)
        tables[k] = (bounds_next, wait)
        bounds, values = bounds_next, np.minimum(1, wait)
    return tables, factor.max()


def exact_price_wait(model, refresh):
    p, gas, limit, edges = (model[k] for k in ("prob", "used", "limit", "edges"))
    gas, limit = gas.astype(object), limit.astype(object)

    @lru_cache(maxsize=8192)
    def wait(k, b, r):
        fees = _next_fee(int(b), gas, limit)
        if k == 2:
            return p[r].sum(axis=2) @ fees.astype(float)
        child = np.stack(
            [
                np.minimum(
                    f,
                    wait(
                        k - 1,
                        int(f),
                        int(np.searchsorted(edges, f, side="right")) if refresh else r,
                    ),
                )
                for f in fees
            ]
        ).astype(float)
        return np.einsum("imj,mj->i", p[r], child)

    return wait


def replay_price(blocks, rows, x, model, refresh):
    if len(x) != len(rows) + 3 or np.any(np.diff(rows) != 1):
        raise ValueError("Expected contiguous episode origins")
    prices = immediate(blocks, np.arange(rows[0], rows[-1] + 4))
    bands = np.searchsorted(model["edges"], prices, side="right")
    state = states(x, model["cuts1"], model["cuts2"])
    tables, fmax = price_tables(model, refresh)
    exact = exact_price_wait(model, refresh)
    offsets = np.full(len(rows), 5, dtype="u1")
    fallbacks = np.zeros(len(rows), dtype="u1")
    for d in range(4):
        live = np.flatnonzero(offsets == 5)
        k = 5 - d
        pos = live + d
        b, s = prices[pos], state[pos]
        bounds, table = tables[k]
        anchor = prices[pos if refresh else live]
        idx = np.searchsorted(bounds, anchor, side="right")
        w = b * table[idx, s]
        near = np.flatnonzero(np.abs(w - b) <= sum(fmax**j for j in range(k - 1)) + b * 1e-12)
        for i in near:
            r = bands[pos[i] if refresh else live[i]]
            w[i] = exact(k, int(b[i]), int(r))[s[i]]
        fallbacks[live[near]] += 1
        offsets[live[b <= w + 16 * np.finfo(float).eps * np.maximum(b, w)]] = d + 1
        if d == 0:
            expected, margin = np.minimum(b, w), w - b
    return pd.DataFrame(
        dict(
            parent_height=blocks.block_number.to_numpy()[rows],
            offset=offsets,
            expected_wei=expected,
            root_margin_wei=margin,
            integer_fallbacks=fallbacks,
        )
    )
