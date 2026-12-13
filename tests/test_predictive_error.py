from itertools import product

import numpy as np

from experiments.math_exp.control_exp.predictive_error.evaluate import distribution
from experiments.math_exp.control_exp.predictive_error.reduce import Days, crps


def test_marked_variogram_and_marginals_by_enumeration():
    # A high first mark changes the distribution of subsequent marks.
    p = np.zeros((2, 32, 2))
    p[:, 0, 0] = [0.8, 0.3]
    p[:, 31, 1] = [0.2, 0.7]
    laws, marks, joint = distribution(dict(prob=p, used=np.arange(32), limit=np.full(32, 31)))
    i, j = np.triu_indices(4, 1)
    for start in range(2):
        vs = np.zeros(6)
        mean = np.zeros(4)
        for path in product((0, 1), repeat=4):
            previous = (start, *path[:-1])
            x = 2 * np.asarray(path)
            prob = np.prod([p[a, 31 * b, b] for a, b in zip(previous, path, strict=True)])
            vs += prob * np.sqrt(np.abs(x[i] - x[j]))
            mean += prob * x
        np.testing.assert_allclose(laws[start] @ marks[start], mean)
        np.testing.assert_allclose(joint[start], vs)


def test_crps_for_unequal_atom_weights():
    # Y=1, Z in {0,2}: E|Z-Y|=1, E|Z-Z'|/2=0.375.
    score = crps(np.array([[0.75, 0.25]]), np.array([[0.0, 2.0]]), np.zeros(1, int), np.ones(1))
    np.testing.assert_allclose(score, [0.625])


def test_utc_resampling_preserves_paired_differences():
    days = Days(np.array([1, 20, 86402, 2 * 86400, 3 * 86400]))
    x = np.arange(5.0)
    np.testing.assert_allclose(days.interval((x + 3) - x), [3, 3, 3])
    assert days.interval(x)[0] == x.mean()
