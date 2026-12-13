import numpy as np
import pytest

from experiments.math_exp.control_exp.stopping_ml import fullness_bin, plans, play, prefix_costs


def two_donors(signal):
    future = np.full((2, 4), 0.5)
    future[1, 0] = signal
    costs = np.array([[100, 90, 120, 125, 130], [100, 105, 95, 90, 84]])
    tree = prefix_costs(future, costs / 100, np.zeros(2, dtype=int), bins=2)
    return future, plans(np.array([[1.0]]), tree, 2)


def test_hand_tree_values_and_nonanticipation():
    future, planned = two_donors(1.5)
    calls = []

    def observe(idx, depth):
        calls.append((idx.tolist(), depth))
        return fullness_bin(future[idx, depth - 1], 2)

    actions = play(planned, 2, 2, observe)
    np.testing.assert_array_equal(actions["one_shot"], [2, 2])
    np.testing.assert_array_equal(actions["rolling"], [2, 2])
    np.testing.assert_array_equal(actions["bellman"], [2, 5])
    assert planned[3]["one_shot"].item() == pytest.approx(0.975)
    assert planned[3]["rolling"].item() == pytest.approx(0.975)
    assert planned[3]["bellman"].item() == pytest.approx(0.87)
    assert calls == [([0, 1], 1), ([1], 2), ([1], 3)]
    # Si nasconde l'unico segnale osservabile che distingue i donatori.
    same, no_signal = two_donors(0.5)
    actions = play(no_signal, 2, 2, lambda idx, d: fullness_bin(same[idx, d - 1], 2))
    np.testing.assert_array_equal(actions["bellman"], [2, 2])
    assert no_signal[3]["bellman"].item() == pytest.approx(0.975)


def test_price_ties_choose_first_without_observations():
    y = np.array([[0, 0.4, 1, 2], [2, 1, 0.4, 0]])
    tree = prefix_costs(y, np.ones((2, 5)), np.array([0, 1]), 2)
    policy = plans(np.array([[0.4, 0.6]]), tree, 2)

    def never(idx, depth):
        pytest.fail("Una decisione già presa ha letto un blocco futuro")

    result = play(policy, 1, 2, never)
    assert all(v.item() == 1 for v in result.values())


def test_expected_cost_equals_full_donor_enumeration():
    rng = np.random.default_rng(42)
    donors = rng.uniform(0, 2, (127, 4))
    labels = rng.integers(0, 3, size=len(donors))
    prior = np.array([0.7, 0.1, 0.2])
    relative = np.column_stack([np.ones(len(donors)), (1 + (donors - 1) / 8).cumprod(axis=1)])
    weights = prior[labels] / np.bincount(labels)[labels]
    planned = plans(prior[None, :], prefix_costs(donors, relative, labels, 4), 4)
    actions = play(planned, len(donors), 4, lambda idx, d: fullness_bin(donors[idx, d - 1], 4))
    for rule, chosen in actions.items():
        realized = relative[np.arange(len(donors)), chosen - 1]
        assert planned[3][rule].item() == pytest.approx(weights @ realized)
