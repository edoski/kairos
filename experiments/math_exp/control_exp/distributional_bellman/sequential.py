"""Empirical Markov kernel for a forecast state that can be observed again after each block."""

import pickle
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from ..paper_ml_features import future_fullness
from ..paper_timing_cohort import load_paper_blocks, paper_origins
from ..paper_timing_policy import _next_fee
from .capacity import OUTPUT, ROOT, load_fit, peak_rss_bytes, predict

CONFIGS = ((16, 1), (32, 1), (32, 4))
GAS_BINS = 32


def signals(blocks, rows, fit):
    means = fit["library"]["means"]
    projection = np.column_stack((means[:, 0], means[:, 1:].mean(axis=1)))
    return np.vstack(
        [
            predict(blocks, batch, fit) @ projection
            for batch in np.array_split(rows, (len(rows) + 16383) // 16384)
        ]
    )


def states(x, cuts1, cuts2):
    group = np.searchsorted(cuts1, x[:, 0])
    state = group * (1 + cuts2.shape[1])
    for j in range(len(cuts2)):
        match = group == j
        state[match] += np.searchsorted(cuts2[j], x[match, 1])
    return state


def fit_kernel(blocks, rows, x, n1, n2, mask=None):
    """Learn a joint transition to (new forecast state, new integer gas header)."""
    quantiles = np.arange(1, n1) / n1
    if mask is None:
        mask = np.ones(len(rows), dtype=bool)
    sample = x[:-1][mask]
    cuts1 = np.quantile(sample[:, 0], quantiles)
    first = np.searchsorted(cuts1, sample[:, 0])
    cuts2 = np.stack(
        [np.quantile(sample[:, 1][first == j], np.arange(1, n2) / n2) for j in range(n1)]
    )
    state = states(x, cuts1, cuts2)
    if len(state) != len(rows) + 1 or np.any(np.diff(rows) != 1):
        raise ValueError("Kernel training requires adjacent source and successor states")
    size = n1 * n2
    used = blocks.gas_used.to_numpy()[rows[mask] + 1]
    limit = blocks.gas_limit.to_numpy()[rows[mask] + 1]
    fullness = 2 * (used / limit)
    mark = np.minimum((fullness * (GAS_BINS / 2)).astype(int), GAS_BINS - 1)
    # Represent each gas interval by a real training header nearest its conditional mean.
    index = []
    for m in range(GAS_BINS):
        members = np.flatnonzero(mark == m)
        index.append(members[np.abs(fullness[members] - fullness[members].mean()).argmin()])
    group = (state[:-1][mask] * GAS_BINS + mark) * size + state[1:][mask]
    counts = np.bincount(group, minlength=size * GAS_BINS * size).reshape(size, GAS_BINS, size)
    total = counts.sum(axis=(1, 2))
    if np.any(total == 0):
        raise ValueError("Forecast state has no training transitions")
    return dict(
        cuts1=cuts1,
        cuts2=cuts2,
        prob=counts / total[:, None, None],
        used=used[index],
        limit=limit[index],
        counts=total,
    )


def policy_tables(kernel):
    """Continuous-price envelope used to certify signs for the integer-valued chain."""
    p = kernel["prob"]
    target = kernel["limit"] // 2
    factor = 1 + (kernel["used"] - target) / (8 * target)
    matrix = np.einsum("imj,m->ij", p, factor)
    values = np.ones(p.shape[0])
    waits = [values]
    for _ in range(4):
        wait = matrix @ values
        waits.append(wait)
        values = np.minimum(1, wait)
    return waits, np.max(factor)


def integer_wait(kernel):
    p, gas, limit = (kernel[key] for key in ("prob", "used", "limit"))

    @lru_cache(maxsize=1024)
    def values(k, base):
        return np.minimum(base, wait(k, base)) if k > 1 else np.full(len(p), base)

    def wait(k, base):
        # Python integer multiplication also supports new periods with very high base fees.
        fees = _next_fee(int(base), gas.astype(object), limit.astype(object))
        child = np.stack([values(k - 1, int(fee)) for fee in fees])
        return np.einsum("imj,mj->i", p, child)

    return wait


def replay(blocks, rows, x, kernel):
    if not np.all(np.diff(rows) == 1) or len(x) != len(rows) + 3:
        raise ValueError("Replay expects a contiguous cohort and three later observable states")
    state = states(x, kernel["cuts1"], kernel["cuts2"])
    parents = np.arange(rows[0], rows[-1] + 4)
    base, gas, limit = [
        blocks[c].to_numpy()[parents] for c in ("base_fee_per_gas", "gas_used", "gas_limit")
    ]
    if int(base.max()) * int(limit.max()) > np.iinfo("i8").max:
        base = base.astype(object)
    prices = np.asarray(_next_fee(base, gas, limit), dtype=np.int64)
    waits, max_factor = policy_tables(kernel)
    exact_wait = integer_wait(kernel)
    offset = np.full(len(rows), 5, dtype=np.uint8)
    root_value = np.empty(len(rows))
    uncertain = np.zeros(len(rows), dtype=np.uint8)
    for d in range(4):
        live = np.flatnonzero(offset == 5)
        index = live + d
        b, s, k = prices[index], state[index], 5 - d
        approx = b * waits[k - 1][s]
        # Along any history each integer update differs from its affine version by <=1 wei.
        # Min and conditional expectation cannot enlarge the uniform error.
        error = sum(max_factor**j for j in range(k - 1)) + b * 1e-12
        near = np.flatnonzero(np.abs(approx - b) <= error)
        for pos in near:
            approx[pos] = exact_wait(k, int(b[pos]))[s[pos]]
        uncertain[live[near]] += 1
        send = b <= approx + 16 * np.finfo(float).eps * np.maximum(b, approx)
        offset[live[send]] = d + 1
        if d == 0:
            root_value[:] = np.minimum(b, approx)
    return pd.DataFrame(
        dict(
            parent_height=blocks.block_number.to_numpy()[rows],
            offset=offset,
            expected_wei=root_value,
            integer_fallbacks=uncertain,
        )
    ), int(uncertain.sum())


def diagnostics(kernel, state, y):
    p = kernel["prob"]
    fullness = 2 * (kernel["used"] / kernel["limit"])
    transition = p.sum(axis=1)
    law = p.sum(axis=2)
    records = []
    lag = []
    mean_mark = np.einsum("imj,m->ij", p, fullness)
    for j in range(4):
        mean = (law @ fullness)[state]
        variance = (law @ fullness**2)[state] - mean**2
        cdf = law.cumsum(axis=1)
        low = fullness[(cdf >= 0.05).argmax(axis=1)][state]
        high = fullness[(cdf >= 0.95).argmax(axis=1)][state]
        obs = y[:, j]
        brier, crps, pred_prob = [], [], []
        for t in (np.arange(40) + 0.5) / 20:
            q = law[:, fullness <= t].sum(axis=1)[state]
            crps.append(((q - (obs <= t)) ** 2).mean())
        for t in (0.25, 1, 1.75):
            q = law[:, fullness <= t].sum(axis=1)[state]
            brier.append(((q - (obs <= t)) ** 2).mean())
            pred_prob.append(q.mean() - (obs <= t).mean())
        records.append(
            dict(
                horizon=j + 1,
                bias=(mean - obs).mean(),
                rmse=np.mean((mean - obs) ** 2) ** 0.5,
                crps=0.05 * sum(crps),
                coverage90=np.mean((low <= obs) & (obs <= high)),
                width90=np.mean(high - low),
                predicted_sd=np.sqrt(np.maximum(0, variance)).mean(),
                brier_target=brier[1],
                calibration_target=pred_prob[1],
                predicted_mean=mean.mean(),
                observed_mean=obs.mean(),
            )
        )
        if j:
            cross = (mean_mark @ np.linalg.matrix_power(transition, j - 1) @ mean_mark).sum(axis=1)[
                state
            ]
            lag.append(
                dict(
                    lag=j,
                    predicted_cross_moment=cross.mean(),
                    observed_cross_moment=np.mean(y[:, 0] * obs),
                )
            )
        law = transition @ law
    return pd.DataFrame(records), pd.DataFrame(lag)


def validation():
    torch.set_num_threads(2)
    blocks = load_paper_blocks(ROOT)
    train, val = [paper_origins(blocks, r) for r in ("training", "validation")]
    fit = load_fit(32)
    started = time.monotonic()
    tx = signals(blocks, np.arange(train[0], train[-1] + 2), fit)
    vx = signals(blocks, np.arange(val[0], val[-1] + 4), fit)
    shared_time = time.monotonic() - started
    y = future_fullness(blocks, val)
    for n1, n2 in CONFIGS:
        started = time.monotonic()
        name = f"sequential_{n1}x{n2}"
        kernel = fit_kernel(blocks, train, tx, n1, n2)
        with (OUTPUT / f"{name}.pkl").open("wb") as stream:
            pickle.dump(kernel, stream, protocol=5)
        seconds_fit = time.monotonic() - started
        started = time.monotonic()
        decisions, uncertain = replay(blocks, val, vx, kernel)
        decisions.to_parquet(OUTPUT / f"{name}_validation.parquet", index=False)
        seconds_replay = time.monotonic() - started
        summary, lag = diagnostics(
            kernel, states(vx[: len(val)], kernel["cuts1"], kernel["cuts2"]), y
        )
        summary.assign(name=name).to_csv(OUTPUT / f"{name}_forecast.csv", index=False)
        lag.to_csv(OUTPUT / f"{name}_dependence.csv", index=False)
        pd.DataFrame(
            [
                dict(
                    name=name,
                    shared_signal_seconds=shared_time,
                    fit_seconds=seconds_fit,
                    replay_seconds=seconds_replay,
                    max_rss_bytes=peak_rss_bytes(),
                    exact_fallback=uncertain,
                    min_state_train=int(kernel["counts"].min()),
                    max_state_train=int(kernel["counts"].max()),
                )
            ]
        ).to_csv(OUTPUT / f"{name}_resources.csv", index=False)


if __name__ == "__main__":
    validation()
