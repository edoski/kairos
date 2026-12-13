import numpy as np

from experiments.math_exp.control_exp.distributional_bellman.research_price import (
    exact_price_wait,
    preimage,
    price_tables,
)
from experiments.math_exp.control_exp.paper_timing_policy import _next_fee


def test_reachable_fee_boundaries_and_continuation_against_enumeration():
    edges = np.array([16, 37])
    used, limit = np.array([0, 3, 5]), np.array([5, 6, 5])
    rng = np.random.default_rng(42)
    p = rng.random((3, 2, 3, 2))
    p /= p.sum(axis=(2, 3), keepdims=True)
    model = dict(prob=p, used=used, limit=limit, edges=edges)
    for g, lim in zip(used, limit, strict=True):
        cut = preimage(edges, g, lim)
        assert np.all(_next_fee(cut - 1, g, lim) < edges)
        assert np.all(_next_fee(cut, g, lim) >= edges)

    def enumerate_wait(k, b, state, band, refresh):
        value = 0.0
        for m, (g, lim) in enumerate(zip(used, limit, strict=True)):
            fee = int(_next_fee(b, g, lim))
            r = np.searchsorted(edges, fee, side="right") if refresh else band
            for j in range(2):
                child = fee if k == 2 else min(fee, enumerate_wait(k - 1, fee, j, r, refresh))
                value += p[band, state, m, j] * child
        return value

    for refresh in (False, True):
        table, fmax = price_tables(model, refresh)
        exact = exact_price_wait(model, refresh)

        for k in range(2, 6):
            bounds, ratio = table[k]
            for b in (1, 15, 16, 33, 37, 39, 101, 100000):
                r = np.searchsorted(edges, b, side="right")
                point = ratio[np.searchsorted(bounds, b, side="right")] * b
                gold = [enumerate_wait(k, b, s, r, refresh) for s in range(2)]
                np.testing.assert_allclose(exact(k, b, r), gold)
                assert np.max(np.abs(gold - point)) <= sum(fmax**j for j in range(k - 1)) + 1e-8
