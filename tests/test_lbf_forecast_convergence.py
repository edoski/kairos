import numpy as np

from experiments.math_exp.control_exp.end_to_end.laurent import quote
from experiments.math_exp.control_exp.laurent_benchmark.forecast_convergence import compare_sample


def test_order_statistics_match_binary_search_for_ties_zero_and_infeasible_target():
    sample = np.array([3, 5, 0, 3, 80])
    draws = np.array([5, 5, 5, 3, 3, 80, 80, 0, 0, 0])
    alphas = (0.2, 0.6, 0.8, 0.95)
    fees, exact, achieved, estimated, reference = compare_sample(sample, draws, 6, alphas)
    for j, alpha in enumerate(alphas):
        fee, p, _ = quote(np.sort(draws), alpha, 6)
        expected, expected_p, _ = quote(np.sort(sample), alpha, 6)
        assert (fees[j], estimated[j]) == (fee, p)
        assert (exact[j], reference[j]) == (expected, expected_p)
        assert achieved[j] == (sample <= fee).mean()
