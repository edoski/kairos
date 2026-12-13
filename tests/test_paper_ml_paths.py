"""Parità fra integrazione per classi e distribuzione discreta enumerata."""

import numpy as np
import pytest

from experiments.math_exp.control_exp.paper_ml_paths import (
    GRID,
    decode,
    forecast_scores,
    path_classes,
    summarize_paths,
)


def test_donor_mixture_matches_enumeration():
    ids = np.tile(np.arange(16), 2)
    fees = np.full((len(ids), 5), 1000)
    y = np.ones((len(ids), 4))
    for j in range(4):
        lower = (ids & (1 << j)) > 0
        fees[:, j + 1] = fees[:, : j + 1].min(axis=1) - lower * (10 + ids)
        y[:, j] = np.where(lower, 0.8, 1.1)
    # Il secondo donatore della classe ha una fullness diversa e lo stesso segno.
    y[16:] += 0.04
    masks = path_classes(y, fees)
    for classes in masks.values():
        np.testing.assert_array_equal(classes, ids)
    library = summarize_paths(y, fees, masks["record"])
    p = np.arange(1, 17) / 136
    w = np.tile(p / 2, 2)
    actions = decode(p[None, :], library)
    for k in range(2, 6):
        rel = fees[:, :k] / fees[:, [0]]
        hits = np.bincount(fees[:, :k].argmin(axis=1), weights=w, minlength=k)
        assert actions["fee"][k].item() == 1 + np.average(rel, weights=w, axis=0).argmin()
        assert actions["hit"][k].item() == 1 + hits.argmax()
    obs = y[[1]]
    for j, score in enumerate(forecast_scores(p[None, :], library, obs)):
        true_cdf = np.array([w[y[:, j] <= threshold].sum() for threshold in GRID])
        crps = 2 * np.mean((true_cdf - (obs[0, j] <= GRID)) ** 2)
        assert score["crps_grid"] == pytest.approx(crps)
        assert score["bias"] == pytest.approx(w @ y[:, j] - obs[0, j])
