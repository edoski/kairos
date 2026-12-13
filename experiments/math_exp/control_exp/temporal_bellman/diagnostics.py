"""Out-of-sample diagnostics for the joint empirical donor law and its stopping rule."""

import numpy as np
import pandas as pd

from ..continuation_bellman.evaluation import continuation_diagnostics
from ..paper_ml_paths import GRID

PAIR_I, PAIR_J = np.triu_indices(4, 1)
THRESHOLDS = np.array([0.25, 1.0, 1.75])


def _paths(values, name):
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != 4 or len(values) == 0:
        raise ValueError(f"{name} must have four horizons and at least one observation")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 2)):
        raise ValueError(f"{name} contains a fullness outside [0,2]")
    return values


def donor_statistics(prototypes, donor_paths=None, donor_labels=None):
    """Sufficient statistics per class; uniform probability on its actual four-step paths.

    With no donors, each class is explicitly a point mass on its supplied prototype.
    """
    centers = _paths(prototypes, "prototypes")
    if (donor_paths is None) != (donor_labels is None):
        raise ValueError("Supply both donor_paths and donor_labels")
    paths = centers if donor_paths is None else _paths(donor_paths, "donor_paths")
    labels = np.arange(len(centers)) if donor_labels is None else np.asarray(donor_labels)
    if labels.shape != (len(paths),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Expected one integer class for each donor")
    if np.any((labels < 0) | (labels >= len(centers))):
        raise ValueError("Donor label outside the prototype library")

    matrix = []
    for group in range(len(centers)):
        y = paths[labels == group].astype(np.float64, copy=False)
        if not len(y):
            raise ValueError("Every probability class needs training donors")
        left, right = y[:, PAIR_I], y[:, PAIR_J]
        matrix.append(
            np.concatenate(
                (
                    y.mean(axis=0),
                    (y**2).mean(axis=0),
                    (y[:, :, None] <= GRID).mean(axis=0).ravel(),
                    (y[:, :, None] <= THRESHOLDS).mean(axis=0).ravel(),
                    (left * right).mean(axis=0),
                    np.sqrt(np.abs(left - right)).mean(axis=0),
                    ((left <= 1) & (right <= 1)).mean(axis=0),
                )
            )
        )
    return np.stack(matrix)


def forecast_diagnostics(
    probabilities,
    prototypes,
    actual,
    price_bands,
    *,
    donor_paths=None,
    donor_labels=None,
    statistics=None,
):
    """Score only held-out actuals. Bands are 0..3 from the fitted initial-price cuts.

    CRPS uses the same 40 midpoint integration grid as the archived forecast audit.
    Brier scores and reliability diagrams use the exact empirical probabilities.
    Variogram scores have exponent 1/2, with equal weights on the six horizon pairs.
    """
    y = _paths(actual, "actual")
    p, bands = np.asarray(probabilities), np.asarray(price_bands)
    if p.ndim != 2 or p.shape != (len(y), len(prototypes)):
        raise ValueError("Expect one probability vector on the class library per origin")
    if (
        bands.shape != (len(y),)
        or not np.issubdtype(bands.dtype, np.integer)
        or np.any((bands < 0) | (bands > 3))
    ):
        raise ValueError("Expect training-defined price band 0..3 for every origin")
    if statistics is not None and (donor_paths is not None or donor_labels is not None):
        raise ValueError("Supply donor paths and labels or precomputed statistics")
    stats = (
        donor_statistics(prototypes, donor_paths, donor_labels)
        if statistics is None
        else np.asarray(statistics)
    )
    widths = [4, 4, len(GRID) * 4, len(THRESHOLDS) * 4, 6, 6, 6]
    if stats.shape != (len(prototypes), sum(widths)) or not np.isfinite(stats).all():
        raise ValueError("Unexpected donor sufficient statistics")

    marginal_names = [
        "forecast_mean",
        "observed_mean",
        "bias",
        "mse",
        "crps_midpoint40",
        "mean_conditional_variance",
        "mean_conditional_sd",
        "brier_at_one",
        "cdf_bias_at_one",
    ]
    dependence_names = [
        "forecast_cross_moment",
        "observed_cross_moment",
        "forecast_conditional_covariance",
        "observed_residual_product",
        "forecast_variogram",
        "observed_variogram",
        "variogram_score",
        "forecast_both_le_one",
        "observed_both_le_one",
        "joint_brier",
    ]
    marginal = np.zeros((5, 4, len(marginal_names)))
    dependence = np.zeros((5, 6, len(dependence_names)))
    # Ten fixed probability bins; final dimension stores counts, probability sum and event count.
    bins = np.zeros((5, 4, len(THRESHOLDS), 10, 3))
    counts = np.r_[np.bincount(bands, minlength=4), len(bands)]
    boundaries = np.cumsum(widths)[:-1]
    horizons = np.arange(4)[None, :, None]
    thresholds = np.arange(len(THRESHOLDS))[None, None, :]

    for start in range(0, len(y), 4096):
        sl = slice(start, start + 4096)
        weights, obs = p[sl], y[sl].astype(np.float64, copy=False)
        if (
            not np.isfinite(weights).all()
            or (weights < 0).any()
            or not np.allclose(weights.sum(1), 1, atol=2e-6, rtol=0)
        ):
            raise ValueError("Invalid prototype probabilities")
        mu, second, cdf, q, cross, variogram, joint = np.split(weights @ stats, boundaries, axis=1)
        cdf = cdf.reshape(len(obs), 4, len(GRID))
        q = q.reshape(len(obs), 4, len(THRESHOLDS))
        residual = obs - mu
        var = np.maximum(0, second - np.square(mu))
        event = obs[:, :, None] <= THRESHOLDS
        cdf_error = cdf - (obs[:, :, None] <= GRID)
        brier_error = q[:, :, 1] - event[:, :, 1]
        m = np.stack(
            (
                mu,
                obs,
                -residual,
                residual**2,
                2 * np.mean(cdf_error**2, axis=2),
                var,
                np.sqrt(var),
                brier_error**2,
                brier_error,
            ),
            axis=-1,
        )
        left, right = obs[:, PAIR_I], obs[:, PAIR_J]
        true_variogram = np.sqrt(np.abs(left - right))
        joint_event = (left <= 1) & (right <= 1)
        d = np.stack(
            (
                cross,
                left * right,
                cross - mu[:, PAIR_I] * mu[:, PAIR_J],
                residual[:, PAIR_I] * residual[:, PAIR_J],
                variogram,
                true_variogram,
                (variogram - true_variogram) ** 2,
                joint,
                joint_event,
                (joint - joint_event) ** 2,
            ),
            axis=-1,
        )
        prob_bin = np.minimum((q * 10).astype(int), 9)
        bin_id = 10 * (len(THRESHOLDS) * horizons + thresholds) + prob_bin
        for g in range(5):
            ix = slice(None) if g == 4 else (bands[sl] == g)
            marginal[g] += m[ix].sum(axis=0)
            dependence[g] += d[ix].sum(axis=0)
            ids = bin_id[ix].ravel()
            for col, weight in enumerate((None, q[ix].ravel(), event[ix].ravel())):
                bins[g, ..., col] += np.bincount(
                    ids, weights=weight, minlength=4 * len(THRESHOLDS) * 10
                ).reshape(4, len(THRESHOLDS), 10)

    marginals, pairs, calibration = [], [], []
    for g, n in enumerate(counts):
        if not n:
            continue
        band = "all" if g == 4 else f"Q{g + 1}"
        for h in range(4):
            scores = dict(zip(marginal_names, marginal[g, h] / n, strict=True))
            for t, threshold in enumerate(THRESHOLDS):
                tally = bins[g, h, t]
                scores[f"ece_at_{threshold:g}"] = np.abs(tally[:, 1] - tally[:, 2]).sum() / n
                for idx, (size, qsum, hits) in enumerate(tally):
                    if size:
                        calibration.append(
                            dict(
                                price_band=band,
                                horizon=h + 1,
                                threshold=threshold,
                                bin_lower=idx / 10,
                                bin_upper=(idx + 1) / 10,
                                n=int(size),
                                forecast_probability=qsum / size,
                                observed_frequency=hits / size,
                            )
                        )
            marginals.append(dict(price_band=band, horizon=h + 1, n=int(n), **scores))
        for k, (i, j) in enumerate(zip(PAIR_I, PAIR_J, strict=True)):
            scores = dict(zip(dependence_names, dependence[g, k] / n, strict=True))
            pairs.append(
                dict(price_band=band, horizon_i=i + 1, horizon_j=j + 1, n=int(n), **scores)
            )
    return dict(
        marginal=pd.DataFrame(marginals),
        calibration=pd.DataFrame(calibration),
        dependence=pd.DataFrame(pairs),
    )


def decision_diagnostics(fees, continuation, price_cuts, offsets):
    """Counterfactual cost of waiting once, then resuming this policy with its initial band."""
    table = continuation_diagnostics(fees, continuation, price_cuts, offsets=offsets)
    # The source audit buckets current price; the kernel keeps the origin band over all five visits.
    table["grouping"] = table.grouping.replace({"price_quartile": "current_price_quartile"})
    initial = np.searchsorted(price_cuts, np.asarray(fees)[:, 0])
    parts = [table]
    for g in np.unique(initial):
        mask = initial == g
        subset = continuation_diagnostics(
            fees[mask], continuation[mask], price_cuts, offsets=offsets[mask]
        )
        parts.append(
            subset[subset.grouping == "overall"].assign(
                grouping="initial_price_quartile", group=str(g + 1)
            )
        )
    out = pd.concat(parts, ignore_index=True)
    for action in ("stop", "wait"):
        errors = out[f"costly_{action}_n"]
        out[f"{action}_loss_if_costly_wei"] = (out[f"{action}_loss_per_visit_wei"] * out.n).div(
            errors.where(errors > 0)
        )
        eligible = out.stop_n if action == "stop" else out.n - out.stop_n
        out[f"costly_fraction_of_{action}"] = errors.div(eligible.where(eligible > 0))
    return out
