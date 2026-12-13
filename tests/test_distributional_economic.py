import numpy as np
import torch

from experiments.math_exp.control_exp.distributional_bellman.economic import (
    realized_soft_cost,
    soft_library,
    soft_plan,
)


def test_sequential_surrogate_has_causal_actions_gradients_and_forced_deadline():
    paths = np.array([[0, 0, 0, 0], [0, 0, 0, 2], [2, 2, 2, 2], [2, 2, 2, 0]])
    fees = np.array(
        [
            [100, 95, 92, 85, 82],
            [100, 95, 92, 85, 90],
            [100, 105, 110, 115, 120],
            [100, 105, 110, 115, 109],
        ]
    )
    costs = soft_library(paths, fees, np.arange(4), 2)
    logits = torch.zeros((1, 4), requires_grad=True)
    gates = soft_plan(logits.softmax(1), costs, 2, 0.01)
    # Paths 0 and 1 share all three decision prefixes. Only the terminal payoff changes.
    prefix = torch.zeros((1, 4), dtype=torch.long)
    prices = torch.tensor(fees[:1], dtype=torch.float32)
    discounted = realized_soft_cost(gates, prefix, prices, 2)
    more = realized_soft_cost(gates, prefix, prices + torch.tensor([[0, 0, 0, 0, 8]]), 2)
    survive = torch.stack([1 - gate[0, 0] for gate in gates]).prod()
    torch.testing.assert_close(more - discounted, (8 * survive).reshape(1), atol=1e-5, rtol=1e-5)
    discounted.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().max() > 0
    gates = [torch.zeros(1, 2**depth) for depth in range(4)]
    assert realized_soft_cost(gates, prefix, prices, 2).item() == fees[0, -1]
    gates[0][:] = 1
    assert realized_soft_cost(gates, prefix, prices, 2).item() == fees[0, 0]


def test_small_temperature_recovers_enumerated_conditional_optimum():
    # A low first observation reveals a strictly decreasing continuation, a high one an increase.
    paths = np.array([[0, 0, 0, 0], [2, 2, 2, 2]])
    fees = np.array([[100, 90, 81, 73, 66], [100, 110, 121, 133, 146]])
    costs = soft_library(paths, fees, np.arange(2), 2)
    gates = soft_plan(torch.tensor([[0.5, 0.5]]).repeat(2, 1), costs, 2, 1e-5)
    realized = realized_soft_cost(gates, torch.from_numpy(paths // 2), torch.Tensor(fees), 2)
    torch.testing.assert_close(realized, torch.tensor([66.0, 110.0]))
