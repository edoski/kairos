"""Origin-conditioned Monte Carlo versus exact summation of joint training trajectories."""

import time

import numpy as np
import pandas as pd

from ..paper_ml_features import future_fullness
from ..paper_ml_paths import fee_paths
from ..paper_timing_cohort import paper_origins
from .capacity import OUTPUT, peak_rss_bytes
from .tree import aggregate_tree, build_tree, evaluate_tree, next_price, observations, replay, solve
from .tree_validation import metrics


def sample_donors(prior, counts, order, draws, rng_cluster, rng_donor):
    """First sample the categorical cluster, then a uniform member of that cluster."""
    cu = np.cumsum(prior, axis=1)
    cu[:, -1] = 1.0
    random = rng_cluster.random((len(prior), draws))
    chosen = np.stack(
        [np.searchsorted(cdf, u, side="right") for cdf, u in zip(cu, random, strict=True)]
    )
    start = np.cumsum(counts) - counts
    donor = start[chosen] + (rng_donor.random(chosen.shape) * counts[chosen]).astype(np.int64)
    return order[donor]


def integer_prices(first, gas, limits):
    if gas.shape != limits.shape or gas.ndim != 3 or gas.shape[2] != 4:
        raise ValueError("Expected [batch, N, 4] gas paths")
    prices = np.empty((*gas.shape[:2], 5), dtype=np.int64)
    prices[:, :, 0] = np.asarray(first)[:, None]
    for depth in range(4):
        prices[:, :, depth + 1] = next_price(
            prices[:, :, depth], gas[:, :, depth], limits[:, :, depth]
        )
    return prices


def sampled_plan(digits, prices, bins):
    n, draws, _ = digits.shape
    code = np.zeros((n, draws), dtype=np.int32)
    rows = np.arange(n)[:, None]
    levels, support = [], []
    for depth in range(4):
        nodes = bins**depth
        group = (rows * nodes + code).ravel()
        support.append(np.bincount(group, minlength=n * nodes).reshape(n, nodes) > 0)
        delta = (prices[:, :, depth + 1] - prices[:, :, depth]).ravel()
        levels.append(
            np.bincount(group, weights=delta, minlength=n * nodes).reshape(n, nodes) / draws
        )
        code = code * bins + digits[:, :, depth]
    stops, gain = solve(levels, bins)
    return stops, gain, support


def simulate(blocks, rows, prior, labels, tree, draws, seed):
    training = paper_origins(blocks, "training")
    order = training[np.argsort(labels, kind="stable")]
    counts = np.bincount(labels)
    rng_cluster, rng_donor = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)
    ]
    known, observe = observations(blocks, rows, tree.edges)
    used, limit, base = (
        blocks[c].to_numpy() for c in ("gas_used", "gas_limit", "base_fee_per_gas")
    )
    batch = max(1, min(256, 65536 // draws))
    frames = []
    for start in range(0, len(rows), batch):
        sl = slice(start, start + batch)
        donor = sample_donors(prior[sl], counts, order, draws, rng_cluster, rng_donor)
        indices = donor[:, :, None] + np.arange(1, 5)
        gas, limits = used[indices], limit[indices]
        fullness = 2 * (gas / limits)
        digits = np.searchsorted(tree.edges, fullness, side="right")
        prices = integer_prices(known[sl], gas, limits)
        stops, gain, support = sampled_plan(digits, prices, tree.bins)

        def reveal(live, d, start=start):
            return observe(start + live, d)

        chosen, backoff = replay(stops, support, tree.bins, reveal)
        # Identical samples separate transport/rounding from Monte Carlo error.
        archived = base[donor[:, :, None] + np.arange(1, 6)]
        ratios = archived / archived[:, :, [0]]
        legacy, ratio_gain, _ = sampled_plan(digits, ratios, tree.bins)
        old, _ = replay(legacy, support, tree.bins, reveal)
        frames.append(
            pd.DataFrame(
                dict(
                    offset=chosen,
                    expected_wei=known[sl] + gain,
                    fallback_depth=backoff,
                    projected_expected_wei=known[sl] * (1 + ratio_gain),
                    projected_offset=old,
                    **{f"mean_fullness_{j + 1}": fullness[:, :, j].mean(axis=1) for j in range(4)},
                    **{
                        f"p_le_one_{j + 1}": (fullness[:, :, j] <= 1).mean(axis=1) for j in range(4)
                    },
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def check_full_transport(blocks, rows, prior, labels, tree):
    """Exhaustive integer enumeration at spread-out origins (reuse training gas and gas limit)."""
    train = paper_origins(blocks, "training")
    indices = train[:, None] + np.arange(1, 5)
    gas = blocks.gas_used.to_numpy()[indices][None, :, :]
    limit = blocks.gas_limit.to_numpy()[indices][None, :, :]
    fullness = future_fullness(blocks, train)
    reference = evaluate_tree(blocks, rows, prior, tree)
    known, _ = observations(blocks, rows, tree.edges)
    records = []
    for i, first in enumerate(known):
        fees = integer_prices(np.array([first]), gas, limit)[0]
        anchored = aggregate_tree(fullness, fees / first, labels, tree.edges)
        checked = evaluate_tree(blocks, rows[i : i + 1], prior[i : i + 1], anchored).iloc[0]
        records.append(
            dict(
                parent_height=blocks.block_number.iat[rows[i]],
                known_wei=first,
                projected_wei=reference.expected_wei.iat[i],
                integer_wei=checked.expected_wei,
                projected_offset=reference.offset.iat[i],
                integer_offset=int(checked.offset),
                root_difference_wei=checked.expected_wei - reference.expected_wei.iat[i],
            )
        )
    return pd.DataFrame(records)


def run_mc(blocks, rows, labels, prior):
    tree = build_tree(blocks, labels, 8, "uniform")
    pos = np.arange(0, len(rows), 97)
    rows, prior = rows[pos], prior[pos]
    fees = fee_paths(blocks, rows)
    exact = evaluate_tree(blocks, rows, prior, tree)
    panel = np.linspace(0, len(rows) - 1, 12, dtype=int)
    check_full_transport(blocks, rows[panel], prior[panel], labels, tree).to_csv(
        OUTPUT / "mc_integer_reference_validation.csv", index=False
    )
    actual = future_fullness(blocks, rows)
    donors = future_fullness(blocks, paper_origins(blocks, "training"))
    counts = np.bincount(labels)
    mean_by_cluster = np.column_stack([np.bincount(labels, weights=d) / counts for d in donors.T])
    prob_by_cluster = np.column_stack(
        [np.bincount(labels, weights=(d <= 1)) / counts for d in donors.T]
    )
    model_mean, model_prob = prior @ mean_by_cluster, prior @ prob_by_cluster
    records, dispersion, forecasts = [], [], []
    for draws in (256, 1024, 4096, 16384):
        roots, aggregate_costs = [], []
        for seed in (2026, 2027, 2028):
            start = time.monotonic()
            result = simulate(blocks, rows, prior, labels, tree, draws, seed)
            elapsed = time.monotonic() - start
            err = result.projected_expected_wei - exact.expected_wei
            roots.append(result.expected_wei.to_numpy())
            ident = dict(draws=draws, seed=seed, bins=8, stride=97)
            for j in range(4):
                means = result[f"mean_fullness_{j + 1}"].to_numpy()
                prob = result[f"p_le_one_{j + 1}"].to_numpy()
                observed = actual[:, j] <= 1
                forecasts.append(
                    dict(
                        **ident,
                        horizon=j + 1,
                        bias=(means - actual[:, j]).mean(),
                        rmse=np.mean((means - actual[:, j]) ** 2) ** 0.5,
                        model_rmse=np.mean((model_mean[:, j] - actual[:, j]) ** 2) ** 0.5,
                        mc_rmse_mean=np.mean((means - model_mean[:, j]) ** 2) ** 0.5,
                        mean_predicted_le_one=prob.mean(),
                        observed_le_one=observed.mean(),
                        brier=np.mean((prob - observed) ** 2),
                        model_brier=np.mean((model_prob[:, j] - observed) ** 2),
                    )
                )
            pd.DataFrame(forecasts).to_csv(OUTPUT / "mc_forecasts_validation.csv", index=False)
            record = metrics(fees, result)
            aggregate_costs.append(record["cost_wei"])
            records.append(
                dict(
                    **ident,
                    **record,
                    seconds=elapsed,
                    process_max_rss_bytes=peak_rss_bytes(),
                    projected_mc_root_bias_wei=err.mean(),
                    projected_mc_root_mae_wei=np.abs(err).mean(),
                    projected_mc_root_rmse_wei=np.sqrt(np.mean(err**2)),
                    projected_disagreement_pct=100
                    * (result.projected_offset != exact.offset).mean(),
                    integer_disagreement_pct=100 * (result.offset != exact.offset).mean(),
                    max_integer_projection_delta_wei=np.abs(
                        result.expected_wei - result.projected_expected_wei
                    ).max(),
                    integer_projection_offset_changes=(
                        result.offset != result.projected_offset
                    ).sum(),
                    realized_delta_exact_wei=record["cost_wei"] - metrics(fees, exact)["cost_wei"],
                )
            )
            print("MC", draws, seed, elapsed, records[-1]["projected_mc_root_mae_wei"], flush=True)
            result.insert(0, "parent_height", blocks.block_number.to_numpy()[rows])
            result.to_parquet(OUTPUT / f"mc_{draws}_{seed}_validation.parquet", index=False)
            pd.DataFrame(records).to_csv(OUTPUT / "mc_validation.csv", index=False)
        dispersion.append(
            dict(
                draws=draws,
                replicas=len(roots),
                n=len(rows),
                mean_within_origin_sd_wei=np.std(roots, axis=0, ddof=1).mean(),
                realized_mean_cost_sd_wei=np.std(aggregate_costs, ddof=1),
            )
        )
        pd.DataFrame(dispersion).to_csv(OUTPUT / "mc_variance_validation.csv", index=False)
