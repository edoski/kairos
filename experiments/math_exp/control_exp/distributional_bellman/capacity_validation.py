"""One fixed-horizon law per origin. Measure distribution quality before interpreting the policy."""

import time
from itertools import combinations

import numpy as np
import pandas as pd

from ..paper_ml_features import future_fullness
from ..paper_ml_paths import GRID, fee_paths, forecast_scores
from ..paper_timing_cohort import paper_origins
from ..paper_timing_metrics import _outcomes
from .capacity import OUTPUT, donor_labels, load_fit, peak_rss_bytes, predict


def diagnostics(y, labels, p, actual):
    """Integrate training-donor moments under each prior and score four held-out coordinates."""
    k = p.shape[1]
    counts = np.bincount(labels, minlength=k)
    if np.any(counts == 0) or y.shape != (len(labels), 4) or actual.shape != (len(p), 4):
        raise ValueError("Invalid donor bank or observed paths")
    pairs = list(combinations(range(4), 2))
    groups = [y[labels == c] for c in range(k)]
    means = np.array([group.mean(0) for group in groups])
    mean_sq = np.array([(group**2).mean(0) for group in groups])
    xy = np.array(
        [[(group[:, j] * group[:, other]).mean() for j, other in pairs] for group in groups]
    )
    # Each full sorted group costs only O(n log n) for all thresholds and interval endpoints.
    endpoint_grid = np.linspace(0, 2, 81)
    cutoffs = np.r_[GRID, endpoint_grid, 1.0]
    cdfs = np.array(
        [
            [
                np.searchsorted(np.sort(group[:, j]), cutoffs, side="right") / len(group)
                for j in range(4)
            ]
            for group in groups
        ]
    )
    cdfs_left = np.array(
        [
            [
                np.searchsorted(np.sort(group[:, j]), endpoint_grid, side="left") / len(group)
                for j in range(4)
            ]
            for group in groups
        ]
    )
    forecast = forecast_scores(p, dict(means=means, cdfs=cdfs[:, :, : len(GRID)]), actual)
    mean = p @ means
    second = p @ mean_sq
    error = actual - mean
    for j in range(4):
        cdf = cdfs[:, j, len(GRID) : -1]
        observed, attainable, widths = [], [], []
        for start in range(0, len(p), 4096):
            sl = slice(start, start + 4096)
            batch_cdf = p[sl] @ cdf
            lower = (batch_cdf >= 0.1).argmax(axis=1)
            upper = (batch_cdf >= 0.9).argmax(axis=1)
            # Include ties at both endpoints, retaining the probability mass of atoms at 0 and 2.
            mass_below = (p[sl] * cdfs_left[:, j, lower].T).sum(axis=1)
            attainable.append(batch_cdf[np.arange(len(lower)), upper] - mass_below)
            observed.append(
                (endpoint_grid[lower] <= actual[sl, j]) & (actual[sl, j] <= endpoint_grid[upper])
            )
            widths.append(endpoint_grid[upper] - endpoint_grid[lower])
        prob = p @ cdfs[:, j, -1]
        truth = actual[:, j] <= 1.0
        calib_bin = np.minimum((10 * prob).astype(int), 9)
        calib = np.bincount(calib_bin, weights=truth - prob, minlength=10)
        forecast[j].update(
            n=len(p),
            avg_predictive_variance=np.mean(second[:, j] - mean[:, j] ** 2),
            residual_mse=np.mean(error[:, j] ** 2),
            p_le_1=prob.mean(),
            observed_le_1=truth.mean(),
            brier_le_1=np.mean((truth - prob) ** 2),
            ece_le_1=np.abs(calib).sum() / len(p),
            interval_observed_coverage=np.concatenate(observed).mean(),
            interval_predictive_mass=np.concatenate(attainable).mean(),
            interval_mean_width=np.concatenate(widths).mean(),
        )
    cross = p @ xy
    dependence = []
    for i, (j, other) in enumerate(pairs):
        conditional_cov = (cross[:, i] - mean[:, j] * mean[:, other]).mean()
        realized_cov = (error[:, j] * error[:, other]).mean()
        dependence.append(
            dict(
                horizon_a=j + 1,
                horizon_b=other + 1,
                avg_predictive_cov=conditional_cov,
                avg_residual_cross=realized_cov,
                cov_error=conditional_cov - realized_cov,
            )
        )
    return pd.DataFrame(forecast), pd.DataFrame(dependence)


def scores(fees, result):
    offsets = result.offset.to_numpy()
    truth, selected, savings, gap = _outcomes(fees, offsets)
    return dict(
        n=len(fees),
        cost_wei=selected.mean(),
        regret_wei=(selected - fees.min(axis=1)).mean(),
        accuracy_pct=100 * np.mean(truth + 1 == offsets),
        savings_pct=100 * savings.mean(),
        over_optimum_pct=100 * gap.mean(),
        expected_wei=result.expected_wei.mean(),
        **{f"offset_{i}_pct": 100 * np.mean(offsets == i) for i in range(1, 6)},
    )


def validate(blocks, k, bins, distribution_only=False):
    fit = load_fit(k)
    rows = paper_origins(blocks, "validation")
    train = paper_origins(blocks, "training")
    model_prefix = f"capacity_K{k}"
    prefix = f"{model_prefix}_B{bins}"
    t0 = time.monotonic()
    p = predict(blocks, rows, fit)
    prediction_seconds = time.monotonic() - t0
    np.save(OUTPUT / f"probabilities_{k}_validation.npy", p)
    labels = donor_labels(blocks, fit)
    if k == 32:
        np.save(OUTPUT / "labels_32.npy", labels)
    forecast, cov = diagnostics(
        future_fullness(blocks, train), labels, p, future_fullness(blocks, rows)
    )
    forecast.to_csv(OUTPUT / f"{model_prefix}_forecast.csv", index=False)
    cov.to_csv(OUTPUT / f"{model_prefix}_dependence.csv", index=False)
    if distribution_only:
        return
    from .tree import build_tree, evaluate_tree

    start = time.monotonic()
    tree = build_tree(blocks, labels, bins=bins)
    construction_seconds = time.monotonic() - start
    start = time.monotonic()
    result = evaluate_tree(blocks, rows, p, tree)
    solve_seconds = time.monotonic() - start
    result.insert(0, "parent_height", blocks.block_number.to_numpy()[rows])
    result.to_parquet(OUTPUT / f"{prefix}_validation.parquet", index=False)
    summary = dict(
        k=k,
        bins=bins,
        **scores(fee_paths(blocks, rows), result),
        build_seconds=construction_seconds,
        solve_seconds=solve_seconds,
        predict_seconds=prediction_seconds,
        max_rss_bytes=peak_rss_bytes(),
        fallbacks=(result.fallback_depth > 0).sum(),
    )
    print(summary, flush=True)
    pd.DataFrame([summary]).to_csv(OUTPUT / f"{prefix}_scores.csv", index=False)
