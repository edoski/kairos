"""Exact four-horizon mean CRPS of a mixture of empirical training donors."""

import numpy as np


def _columns(data, y=None):
    labels = np.asarray(data["labels"], dtype=np.intp)
    paths = np.asarray(data["targets"], dtype=np.float64)
    size = int(labels.max()) + 1
    counts = np.bincount(labels)
    if paths.shape != (len(labels), 4) or not counts.all():
        raise ValueError("Expected four horizons and nonempty donor classes")
    if y is not None:
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 2 or y.shape[1] != 4 or not np.isfinite(y).all():
            raise ValueError("Invalid observed fullness")
    result = np.zeros((size if y is None else len(y), size))
    for h in range(4):
        order = np.argsort(paths[:, h])
        donors, groups = paths[order, h], labels[order]
        if y is None:
            query = donors
        else:
            index = np.argsort(y[:, h])
            query = y[index, h]
        for k, n in enumerate(counts):
            x = donors[groups == k]
            prefix = np.r_[0.0, x.cumsum()]
            # Sum distances to points on either side of each query in sorted order.
            j = np.searchsorted(x, query)
            d = ((2 * j - n) * query + prefix[-1] - 2 * prefix[j]) / n
            if y is None:
                result[:, k] += np.bincount(groups, weights=d) / counts
            else:
                result[index, k] += d
    return result / 4


def distances(data):
    """D[j,k] = mean over horizons of E|donor_j - donor_k|, independent draws."""
    matrix = _columns(data)
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-10, rtol=0)
    return (matrix + matrix.T) / 2


def observed(data, y):
    """A[i,k] = mean over horizons of E|donor_k - observation_i|."""
    return _columns(data, y)


def score(P, A, D):
    """One exact CRPS per origin, averaged over the four future fullnesses."""
    if P.shape != A.shape or np.any(P < 0) or not np.allclose(P.sum(1), 1, atol=1e-10, rtol=0):
        raise ValueError("Invalid mixture weights")
    values = np.einsum("ij,ij->i", P, A) - 0.5 * np.einsum("ij,ij->i", P, P @ D)
    if not np.isfinite(values).all() or np.any(values < -1e-10):
        raise ArithmeticError("Invalid donor CRPS")
    return values


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    x = rng.integers(0, 9, (11, 4)) / 4
    labels = np.arange(len(x)) % 3
    data = dict(labels=labels, targets=x)
    y = np.vstack((rng.random((5, 4)) * 2, x[:2]))
    p = rng.dirichlet(np.ones(3), len(y))
    p[0] = [1, 0, 0]
    w = p[:, labels] / np.bincount(labels)[labels]
    brute = (w * np.abs(y[:, None] - x).mean(2)).sum(1)
    brute -= 0.5 * (w @ np.abs(x[:, None] - x).mean(2) * w).sum(1)
    np.testing.assert_allclose(
        score(p, observed(data, y), distances(data)), brute, atol=1e-14, rtol=0
    )
    print("Donor CRPS matches direct enumeration.")
