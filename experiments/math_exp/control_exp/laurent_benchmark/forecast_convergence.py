"""Finite-donor quadrature error from independent resampling, for every eligible origin."""

import time

import numpy as np
import pandas as pd

from ..end_to_end.laurent import ALPHAS, DONORS, MAX_TIP, SEED
from .forecast_replay import BASE, DAYS


def compare_sample(sample, draws, cap=MAX_TIP, alphas=ALPHAS):
    """Minimal fee and achieved probability under two empirical laws at the same bid."""
    alphas = np.asarray(alphas)
    fees = np.minimum(cap, np.sort(draws)[np.ceil(alphas * len(draws)).astype(int) - 1])
    exact = np.minimum(cap, np.sort(sample)[np.ceil(alphas * len(sample)).astype(int) - 1])
    p_at_fee = np.mean(sample[:, None] <= fees, axis=0)
    p_in_draws = np.mean(draws[:, None] <= fees, axis=0)
    p_at_exact = np.mean(sample[:, None] <= exact, axis=0)
    return fees, exact, p_at_fee, p_in_draws, p_at_exact


def main():
    before = time.monotonic()
    folder = BASE / "laurent_benchmark/forecast"
    rows = []
    for day in DAYS:
        with np.load(folder / f"thresholds_{day}.npz") as data:
            matrix, heights = data["thresholds"], data["origin"]
        assert matrix.shape == (len(heights), DONORS)
        actions = pd.read_parquet(folder / f"actions_{day}.parquet")
        actions = actions.sort_values(["parent_height", "alpha"])
        assert np.array_equal(actions.parent_height, np.repeat(heights, len(ALPHAS)))
        assert np.array_equal(actions.alpha, np.tile(ALPHAS, len(heights)))
        quote = actions.q_wei.to_numpy().reshape(len(heights), len(ALPHAS))
        predictions = actions.p_pred.to_numpy().reshape(quote.shape)
        for i, (h, sample) in enumerate(zip(heights, matrix, strict=True)):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, int(h)]))
            draws = rng.choice(sample, 2500)
            for n in (100, 500, 2500):
                fees, exact, p_fee, p_mc, p_exact = compare_sample(sample, draws[:n])
                assert np.array_equal(quote[i], exact) and np.array_equal(p_exact, predictions[i])
                for j, a in enumerate(ALPHAS):
                    rows.append((day, h, a, n, fees[j], exact[j], p_mc[j], p_fee[j], p_exact[j]))
    data = pd.DataFrame(
        rows,
        columns=[
            "day",
            "parent_height",
            "alpha",
            "scenarios",
            "mc_q",
            "exact_q",
            "mc_probability",
            "exact_probability_at_mc_q",
            "exact_probability",
        ],
    )
    pilot = pd.read_csv(folder / "convergence_pilot.csv")
    pilot_check = data.loc[data.parent_height.isin(pilot.parent_height), list(pilot)]
    pd.testing.assert_frame_equal(
        pilot.reset_index(drop=True), pilot_check.reset_index(drop=True), check_exact=True
    )
    data.to_parquet(folder / "convergence_all.parquet", index=False)
    data["split"] = np.where(data.day == DAYS[0], "validation", "test")
    data["exact_fee_recovered"] = data.mc_q == data.exact_q
    data["probability_error"] = abs(data.mc_probability - data.exact_probability_at_mc_q)
    data["fee_error"] = abs(data.mc_q - data.exact_q)
    data["constraint_met_in_finite_law"] = data.exact_probability_at_mc_q >= data.alpha
    summary = data.groupby(["split", "scenarios", "alpha"]).agg(
        n=("parent_height", "size"),
        fee_agreement=("exact_fee_recovered", "mean"),
        mean_abs_probability_error=("probability_error", "mean"),
        maximum_probability_error=("probability_error", "max"),
        mean_abs_wei_error=("fee_error", "mean"),
        constraint_met_in_finite_law=("constraint_met_in_finite_law", "mean"),
    )
    summary.to_csv(folder / "convergence_by_split.csv")
    print(f"Verified {len(data):,} paired inversions, {time.monotonic() - before:.1f} seconds.")


if __name__ == "__main__":
    main()
