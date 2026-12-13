import numpy as np

from experiments.math_exp.control_exp.paper_ml_prototypes import donor_library


def test_32_cluster_prior_recovers_empirical_fullness_and_outcome_law():
    rng = np.random.default_rng(2026)
    labels = np.repeat(np.arange(32), np.arange(32) + 1)
    y = rng.uniform(0, 2, (len(labels), 4))
    fees = rng.integers(10, 21, size=(len(labels), 5))
    law = donor_library(y, fees, labels)
    prior = law["prior"]
    np.testing.assert_allclose(prior @ law["means"], y.mean(axis=0))
    np.testing.assert_allclose(prior @ law["relative"], (fees / fees[:, [0]]).mean(axis=0))
    for k in range(2, 6):
        earliest = fees[:, :k].argmin(axis=1)
        empirical = np.bincount(earliest, minlength=k) / len(labels)
        np.testing.assert_allclose(prior @ law["hits"][k], empirical)
