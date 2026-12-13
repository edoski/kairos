"""Numerical and filtration tests for the inactive five-opportunity recursion."""

import numpy as np
import pytest

from experiments.math_exp.control_exp.distributional_bellman.tree import (
    aggregate_tree,
    pooled_children,
    replay,
    solve,
)
from experiments.math_exp.control_exp.distributional_bellman.tree_mc import (
    integer_prices,
    sample_donors,
    sampled_plan,
)
from kairos.temporal import _forming_child_base_fee


def test_observed_prefix_beats_commitment_but_cannot_see_suffix():
    prices = np.array([[[100, 90, 120, 125, 130], [100, 105, 95, 90, 84]]])
    digits = np.zeros((1, 2, 4), dtype=int)

    def decide(signal):
        digits[0, 1, 0] = signal
        stop, gain, support = sampled_plan(digits, prices, 2)
        calls = []

        def observe(live, d):
            calls.append(d)
            return np.array([digits[0, 0, d - 1]])

        offsets, _ = replay(stop, support, 2, observe)
        return 100 + gain.item(), offsets.item(), calls

    assert decide(1) == (87, 2, [1])
    assert decide(0) == (97.5, 2, [1])
    # Both suffixes lead to the same decision at a shared prefix.
    stop, _, support = sampled_plan(digits, prices, 2)
    offsets, _ = replay(stop, support, 2, lambda live, d: digits[0, 1, [d - 1]])
    assert offsets.item() == 2


def test_archive_matches_exhaustive_enumeration():
    rng = np.random.default_rng(42)
    donors = rng.random((127, 4)) * 2
    fees = integer_prices(
        np.array([101]), np.rint(donors[None] * 50).astype(int), np.full((1, len(donors), 4), 100)
    )[0]
    labels = rng.integers(0, 3, len(donors))
    p = np.array([0.7, 0.1, 0.2])
    tree = aggregate_tree(donors, fees / 101, labels, np.array([0.5, 1, 1.5]))
    stop, gain = solve([p[None] @ inc for inc in tree.increments], tree.bins)
    stops = [np.repeat(s, len(donors), axis=0) for s in stop]
    support = [c.sum(axis=0, keepdims=True) > 0 for c in tree.counts]
    offset, _ = replay(
        stops,
        support,
        tree.bins,
        lambda idx, d: np.searchsorted(tree.edges, donors[idx, d - 1], side="right"),
    )
    weighted = p[labels] / np.bincount(labels)[labels]
    assert 101 * (1 + gain.item()) == pytest.approx(
        weighted @ fees[np.arange(len(donors)), offset - 1]
    )
    assert weighted @ fees.min(axis=1) < 101 * (1 + gain.item())


def test_integer_paths_odd_limits_small_fees_and_overflow():
    known = np.array([7, 10**12], dtype=np.int64)
    limits = np.array([[[11, 11, 11, 11]], [[60_000_001] * 4]])
    used = np.array([[[6, 0, 11, 5]], [[60_000_001, 0, 30_000_000, 40_000_001]]])
    sim = integer_prices(known, used, limits)
    for i, first in enumerate(known):
        current = int(first)
        for j in range(4):
            current = _forming_child_base_fee(current, int(used[i, 0, j]), int(limits[i, 0, j]))
            assert current == sim[i, 0, j + 1]


def test_two_stage_sampling_and_first_tie():
    rngs = [np.random.default_rng(x) for x in (2026, 2027)]
    sample = sample_donors(
        np.array([[0.2, 0.8], [1, 0]]), np.array([2, 1]), np.array([4, 8, 7]), 50000, *rngs
    )
    np.testing.assert_allclose(
        [(sample[0] == k).mean() for k in (4, 8, 7)], [0.1, 0.1, 0.8], atol=0.006
    )
    assert np.all(sample[1] != 7)
    stops, _, support = sampled_plan(np.zeros((1, 2, 4), int), np.ones((1, 2, 5)), 4)
    offset, _ = replay(stops, support, 4, lambda *_: pytest.fail("Stopped root queried its future"))
    assert offset.item() == 1


def test_pooled_bins_respect_training_counts_and_are_contiguous():
    child = np.repeat(np.arange(8), [2, 3, 7, 0, 1, 3, 0, 1])
    route = pooled_children(child, 8, 1, 5)[0]
    assert np.all(np.diff(route) >= 0)
    counts = np.unique(route[child], return_counts=True)[1]
    assert counts.min() >= 5
    assert len(counts) == 3


def test_nearest_supported_sibling_tie_and_stop_on_numerical_equality():
    # An unrepresented middle digit rounds towards the smaller supported child.
    stops = [
        np.zeros((1, 1), bool),
        np.array([[True, False, False]]),
        np.ones((1, 9), bool),
        np.ones((1, 27), bool),
    ]
    support = [
        np.array([[True]]),
        np.array([[True, False, True]]),
        np.ones((1, 9), bool),
        np.ones((1, 27), bool),
    ]
    seen = []

    def observe(live, depth):
        seen.append(depth)
        return np.ones(len(live), int)

    offsets, backoff = replay(stops, support, 3, observe)
    assert (offsets.item(), backoff.item(), seen) == (2, 1, [1])

    # The archived hard-min selects stop at a 1-ulp perturbation of equality.
    deltas = [np.full((1, 2**d), -0.25 * np.finfo(float).eps) for d in range(4)]
    tied, gain = solve(deltas, 2, lambda d, i, j: np.ones(len(i)))
    assert tied[0].item() and gain.item() == 0
