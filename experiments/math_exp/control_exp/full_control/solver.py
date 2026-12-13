"""Use the archived two-regime solver on already encoded frozen market states."""

import numpy as np

from ..end_to_end import bellman


def action_scores(model, bands, states, fees, tips, penalty, curve, *, fine=False):
    states, fees, bands = map(np.asarray, (states, fees, bands))
    if (
        fees.ndim != 2
        or fees.shape[1] != bellman.K
        or len(fees) == 0
        or fees.dtype.kind not in "iu"
        or np.any(fees < 1)
        or states.shape != fees.shape
        or states.dtype.kind not in "iu"
        or bands.shape != (len(fees),)
        or bands.dtype.kind not in "iu"
        or not np.array_equal(bands, np.searchsorted(model["price_cuts"], fees[:, 0]))
    ):
        raise ValueError("Expected five causal integer fees and states, with a fixed origin band")
    tips = np.asarray(tips)
    if (
        tips.ndim != 1
        or tips.dtype.kind not in "iu"
        or not len(tips)
        or tips[0] != 0
        or np.any(tips[1:] <= tips[:-1])
        or not np.isfinite(penalty)
        or tips[-1] > penalty
        or curve["features"] != ["log_q"]
    ):
        raise ValueError("Invalid bid grid, terminal penalty or decision inclusion curve")
    p = bellman.inclusion(tips, 0, 0, 0, curve)
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)) or np.any(np.diff(p) < 0):
        raise ValueError("Invalid inclusion probabilities on the admissible bid grid")
    if len(model["kernels"]) != len(model["price_cuts"]) + 1:
        raise ValueError("Missing origin-price band")

    kernels = []
    for band, kernel in enumerate(model["kernels"]):
        mu = kernel["prob"]
        n = len(mu)
        gas, limits = kernel["used"], kernel["limit"]
        if (
            mu.shape != (n, len(gas), n)
            or not np.isfinite(mu).all()
            or np.any(mu < 0)
            or not np.allclose(mu.sum(axis=(1, 2)), 1, atol=2e-13, rtol=0)
            or gas.shape != limits.shape
            or np.any(limits < 2)
            or np.any((gas < 0) | (gas > limits))
            or np.any((states[bands == band] < 0) | (states[bands == band] >= n))
        ):
            raise ValueError("Invalid joint transition, header mark or encoded state")
        # Sum both inclusion branches of Q separately for every source state and bid.
        pi = (gas[:, None] >= bellman.L) * p
        mark_mass = mu.sum(axis=2)
        if not np.allclose(mark_mass @ pi + mark_mass @ (1 - pi), 1, atol=2e-13, rtol=0):
            raise ValueError("Invalid controlled transition probabilities")
        # seq_scores accepts two coordinate columns. A single ordinal coordinate with
        # cuts halfway between integer IDs indexes these already-frozen states exactly.
        kernels.append(dict(kernel, cuts1=np.empty(0), cuts2=(np.arange(1, n) - 0.5)[None, :]))
    coordinates = np.stack((np.zeros_like(states), states), axis=-1)
    return bellman.seq_scores(
        fees, coordinates, dict(model, kernels=kernels), tips, penalty, curve, fine
    )


def scores(model, bands, states, fees, sigma, *, fine=False):
    penalty, tips = bellman.parameters(sigma)
    curve = bellman.read_config(bellman.PILOT / "phase7_3/critical_candidate_models.json")[
        "models"
    ]["priority_log"]
    return action_scores(model, bands, states, fees, tips, penalty, curve, fine=fine), tips


def paths(model, bands, states, fees, sigma, *, fine=False):
    """Five active bids in wei/gas on the surviving branch; -1 is an inactive wait."""
    table, tips = scores(model, bands, states, fees, sigma, fine=fine)
    return bellman.choose_paths(table, tips)
