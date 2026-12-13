"""Simulate the fixed sequential hard-min policy under its frozen joint state/mark kernel."""

import pickle
import time

import numpy as np
import pandas as pd
import torch

from ..paper_timing_cohort import load_paper_blocks, paper_origins
from ..paper_timing_ml import digest
from .capacity import OUTPUT, ROOT, peak_rss_bytes
from .combination import immediate, load_encoder
from .sequential import integer_wait, policy_tables, signals, states
from .tree import next_price


def simulate(kernel, initial_state, initial_fee, draws, rng):
    """Return one paid fee per path and all four fullness observations [batch,N,4]."""
    p = kernel["prob"]
    n_states = len(p)
    cdf = np.cumsum(p.reshape(n_states, -1), axis=1)
    cdf[:, -1] = 1.0
    # Disjoint CDF ranges implement one batched inversion for arbitrary current states.
    stride = cdf.shape[1]
    stacked = (cdf + 2.0 * np.arange(n_states)[:, None]).ravel()
    waits, max_factor = policy_tables(kernel)
    exact = integer_wait(kernel)
    state = np.broadcast_to(initial_state[:, None], (len(initial_state), draws)).copy()
    base = np.broadcast_to(initial_fee[:, None], state.shape).copy()
    paths = np.empty((*state.shape, 4))
    paid = np.zeros_like(base)
    fallbacks = 0
    for d in range(4):
        k = 5 - d
        # The decision sees only current fee, current model state and the remaining horizon.
        i, j = np.nonzero(paid == 0)
        b, s = base[i, j], state[i, j]
        wait = b * waits[k - 1][s]
        bound = sum(max_factor**h for h in range(k - 1)) + b * 1e-12
        near = np.flatnonzero(np.abs(wait - b) <= bound)
        if near.size:
            for price in np.unique(b[near]):
                ix = near[b[near] == price]
                wait[ix] = exact(k, int(price))[s[ix]]
            fallbacks += len(near)
        send = b <= wait + 16 * np.finfo(float).eps * np.maximum(b, wait)
        paid[i[send], j[send]] = b[send]
        u = 2.0 * state + rng.random(state.shape)
        picked = np.searchsorted(stacked, u, side="right") - stride * state
        if np.any((picked < 0) | (picked >= stride)):
            raise ArithmeticError("Sampled a transition outside its current state")
        mark, state = np.divmod(picked, n_states)
        used, limit = kernel["used"][mark], kernel["limit"][mark]
        paths[:, :, d] = 2.0 * (used / limit)
        base = next_price(base, used, limit)
    return np.where(paid == 0, base, paid), paths, fallbacks


def expected_fullness(kernel, initial_state):
    prob = kernel["prob"]
    mark = 2 * (kernel["used"] / kernel["limit"])
    moment = prob.sum(axis=2) @ mark
    transition = prob.sum(axis=1)
    columns = []
    for _ in range(4):
        columns.append(moment[initial_state])
        moment = transition @ moment
    return np.stack(columns, axis=1)


def audit():
    torch.set_num_threads(2)
    artifact = OUTPUT / "combination_64_price.pkl"
    with artifact.open("rb") as stream:
        model = pickle.load(stream)
    blocks = load_paper_blocks(ROOT)
    validation = paper_origins(blocks, "validation")
    # Spread the independent integration check over all validation dates.
    pos = np.linspace(0, len(validation) - 1, 128, dtype=int)
    rows = validation[pos]
    first = immediate(blocks, rows)
    regime = np.searchsorted(model["price_cuts"], first)
    x = signals(blocks, rows, load_encoder(model))
    reference = pd.read_parquet(OUTPUT / "combination_64_price_validation.parquet").iloc[pos]
    np.testing.assert_array_equal(reference.parent_height, blocks.block_number.to_numpy()[rows])
    deterministic = reference.expected_wei.to_numpy()
    digest_model, digest_encoder = digest(artifact), digest(ROOT / model["fit"])
    score_rows, forecast_rows = [], []
    for draws in (256, 1024, 4096, 16384):
        for seed in (2026, 2027, 2028):
            start = time.monotonic()
            avg, var = np.empty(len(rows)), np.empty(len(rows))
            means, reference_means = np.empty((len(rows), 4)), np.empty((len(rows), 4))
            fallbacks = 0
            for band, kernel in enumerate(model["kernels"]):
                group = np.flatnonzero(regime == band)
                if not group.size:
                    continue
                rng = np.random.default_rng(np.random.SeedSequence([seed, band]))
                state = states(x[group], kernel["cuts1"], kernel["cuts2"])
                reference_means[group] = expected_fullness(kernel, state)
                batch = max(1, 65536 // draws)
                for head in range(0, len(group), batch):
                    sl = slice(head, head + batch)
                    ix = group[sl]
                    paid, paths, count = simulate(kernel, state[sl], first[ix], draws, rng)
                    avg[ix], var[ix] = paid.mean(axis=1), paid.var(axis=1, ddof=1)
                    means[ix] = paths.mean(axis=1)
                    fallbacks += count
            diff = avg - deterministic
            mc_se = np.sqrt(var.sum() / draws) / len(rows)
            names = dict(draws=draws, seed=seed, n=len(rows))
            score_rows.append(
                dict(
                    **names,
                    expected_reference_wei=deterministic.mean(),
                    estimated_policy_cost_wei=avg.mean(),
                    delta_wei=diff.mean(),
                    mc_se_wei=mc_se,
                    rmse_origin_wei=np.sqrt(np.mean(diff**2)),
                    fallbacks=fallbacks,
                    elapsed_seconds=time.monotonic() - start,
                    process_max_rss_bytes=peak_rss_bytes(),
                    kernel_sha256=digest_model,
                    encoder_sha256=digest_encoder,
                )
            )
            for j in range(4):
                step = means[:, j] - reference_means[:, j]
                forecast_rows.append(
                    dict(
                        **names,
                        horizon=j + 1,
                        mc_mean=means[:, j].mean(),
                        reference_mean=reference_means[:, j].mean(),
                        delta=step.mean(),
                        rmse=np.sqrt(np.mean(step**2)),
                    )
                )
            print(draws, seed, "cost delta, MC SE", diff.mean(), mc_se, flush=True)
    pd.DataFrame(score_rows).to_csv(OUTPUT / "sequential_mc_validation.csv", index=False)
    pd.DataFrame(forecast_rows).to_csv(
        OUTPUT / "sequential_mc_forecast_validation.csv", index=False
    )


if __name__ == "__main__":
    audit()
