"""Independent finite-queue check of the event in §§4–6 of Laurent et al.

This diagnostic uses a known, fixed execution order. It does not choose a bid
for an Ethereum episode or supply outcomes to any policy evaluator.
"""

import json
import math

import numpy as np
from scipy.linalg import expm

from ..end_to_end.laurent import GAS, SEED
from ..end_to_end.laurent_historical import scenario_thresholds


def fixed_order_probability(queue, block_limit, floors, shares, expected_blocks):
    """Probability that the last member of a strict prefix is included by T.

    Queue entries contain gasprice, admission gas limit and realized gas used.
    Rows are already in the miner's fixed order. A block stops at the first
    ineligible member, as in §5. Its floor is drawn independently per block.
    """
    if not queue or block_limit <= 0 or not np.isfinite(expected_blocks) or expected_blocks < 0:
        raise ValueError("A nonempty queue, valid capacity and Poisson intensity are required")
    if not len(floors) or len(floors) != len(shares) or min(floors) < 0 or min(shares) < 0:
        raise ValueError("Invalid discrete miner-floor distribution")
    if not np.isclose(sum(shares), 1) or any(
        price < 0 or not 0 < used <= limit for price, limit, used in queue
    ):
        raise ValueError("Invalid miner shares or transaction marks")

    # State i is the number of already mined transactions before the block.
    n = len(queue)
    transition = np.zeros((n + 1, n + 1))
    for mined in range(n):
        for floor, share in zip(floors, shares, strict=True):
            end, room = mined, block_limit
            while end < n:
                price, limit, used = queue[end]
                if price < floor or limit > room:
                    break
                room -= used
                end += 1
            transition[mined, end] += share
    transition[n, n] = 1.0
    # Average P**k over all k~Poisson(lambda), including k=0.
    distribution = expm(expected_blocks * (transition - np.eye(n + 1)))
    return float(distribution[0, n])


def historical_checks():
    """Compare exact inclusion with the independent stochastic code on a shared special case."""
    scenarios, expected_blocks = 2500, 2.0
    floors, shares = [8, 15], [0.6, 0.4]
    # One incumbent at price 15 leaves no room. A subsequent block has
    # probability 0.6 of accepting the target (price 8) at its floor.
    queue = [(15, GAS, GAS), (8, GAS, GAS)]
    exact = fixed_order_probability(queue, GAS, floors, shares, expected_blocks)
    one = fixed_order_probability(queue[-1:], GAS, floors, shares, expected_blocks)
    np.testing.assert_allclose(one, 1 - math.exp(-expected_blocks * shares[0]), atol=1e-14)
    # Time to two events is the sum of an Exp(lambda) and an Exp(0.6*lambda).
    analytic = 1 - (
        math.exp(-expected_blocks * shares[0]) - shares[0] * math.exp(-expected_blocks)
    ) / (1 - shares[0])
    np.testing.assert_allclose(exact, analytic, atol=1e-14)
    samples = scenario_thresholds(
        horizon_seconds=60,
        past_block_count=20,
        periods=10,
        limits=[GAS],
        arrival_counts=[0] * 10,
        past_gas=[GAS],
        past_ratios=[1.0],
        recent_prices=[15],
        miner_floors=floors,
        miner_shares=shares,
        pending=[(0, 0, GAS, 15)],
        delay_s=0,
        scenarios=scenarios,
        seed=SEED,
    )
    estimate = float((samples <= 8).mean())
    se = math.sqrt(exact * (1 - exact) / scenarios)
    if abs(estimate - exact) > 4 * se:
        raise AssertionError("Section 6 estimator disagrees with section 5 reference")
    return dict(
        seed=SEED,
        scenarios=scenarios,
        poisson_mean=expected_blocks,
        single_exact=one,
        two_exact=exact,
        two_monte_carlo=estimate,
        monte_carlo_standard_error=se,
        standardized_difference=(estimate - exact) / se,
    )


if __name__ == "__main__":
    print(json.dumps(historical_checks(), indent=2))
