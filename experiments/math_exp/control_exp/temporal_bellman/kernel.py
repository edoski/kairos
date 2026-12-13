"""Frozen sequential Bellman architecture, with a replaceable trajectory encoder."""

import numpy as np
import pandas as pd

from ..continuation_bellman.backward import stop_now
from ..distributional_bellman import research_kernel, sequential
from ..distributional_bellman.combination import immediate


def signals(probabilities, donor_means):
    """Project a joint prior onto the same two statistics used by the frozen MLP."""
    p = np.asarray(probabilities)
    means = np.asarray(donor_means, dtype=np.float64)
    if (
        p.ndim != 2
        or means.shape != (p.shape[1], 4)
        or not np.isfinite(means).all()
        or np.any((means < 0) | (means > 2))
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Expected joint path weights and corresponding means on [0,2]^4")
    projection = np.column_stack((means[:, 0], means[:, 1:].mean(axis=1)))
    return p @ projection


def _check(blocks, rows, x, extra):
    rows = np.asarray(rows)
    x = np.asarray(x)
    if (
        rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or not len(rows)
        or rows[0] < 0
        or rows[-1] + extra >= len(blocks)
        or np.any(np.diff(rows) != 1)
        or x.shape != (len(rows) + extra, 2)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected contiguous parent rows with two signals per visible header")
    heights = blocks.block_number.to_numpy()[rows[0] : rows[-1] + extra + 1]
    if np.any(np.diff(heights) != 1):
        raise ValueError("Missing observed header within the cohort")
    return rows, x


def fit(blocks, rows, x, n1=32):
    """Count training (next integer gas mark, renewed state) pairs per origin-price band."""
    if n1 not in (32, 64):
        raise ValueError("Expected 32x4 or 64x4 training partition")
    rows, x = _check(blocks, rows, x, 1)
    return research_kernel.fit_model(blocks, rows, x, {"n1": n1})


def replay(blocks, rows, x, model):
    """Apply the frozen sign certificate at every parent, including post-stop diagnostics.

    ``x[i+j]`` is the signal at parent ``rows[i]+j``. Each of the four Q columns
    conditions on that observed state and the *original* price band. No future
    price enters Q. Q uses the affine approximation within the reported bound
    and falls back to the enumerated integer law whenever the sign is ambiguous.
    """
    rows, x = _check(blocks, rows, x, 3)
    prices = immediate(blocks, np.arange(rows[0], rows[-1] + 4))
    bands = np.searchsorted(model["price_cuts"], prices[: len(rows)])
    q = np.empty((len(rows), 4))
    offsets = np.full(len(rows), 5, dtype=np.uint8)
    fallbacks = np.zeros(len(rows), dtype=np.uint8)
    root_bound = np.empty(len(rows))
    for band, kernel in enumerate(model["kernels"]):
        origins = np.flatnonzero(bands == band)
        if not len(origins):
            continue
        if "partition" in kernel:
            state = research_kernel.encode(x, kernel["partition"])
        else:
            # The first freeze stores its original quantile cuts directly.
            state = sequential.states(x, kernel["cuts1"], kernel["cuts2"])
        waits, factor = sequential.policy_tables(kernel)
        integer_q = sequential.integer_wait(kernel)
        for step in range(4):
            k = 5 - step
            at = origins + step
            fee = prices[at]
            current = state[at]
            wait = fee * waits[k - 1][current]
            bound = sum(factor**j for j in range(k - 1)) + fee * 1e-12
            near = np.flatnonzero(np.abs(wait - fee) <= bound)
            for i in near:
                wait[i] = integer_q(k, int(fee[i]))[current[i]]
            bound[near] = 0
            q[origins, step] = wait
            alive = offsets[origins] == 5
            fallbacks[origins[near]] += alive[near]
            offsets[origins[alive & stop_now(fee, wait)]] = step + 1
            if step == 0:
                root_bound[origins] = bound
    root_fee = prices[: len(rows)]
    actions = pd.DataFrame(
        dict(
            parent_height=blocks.block_number.to_numpy()[rows],
            offset=offsets,
            expected_wei=np.minimum(root_fee, q[:, 0]),
            root_margin_wei=q[:, 0] - root_fee,
            root_bound_wei=root_bound,
            integer_fallbacks=fallbacks,
        )
    )
    return actions, q
