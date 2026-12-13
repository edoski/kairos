import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.distributional_bellman.sequential import (
    integer_wait,
    policy_tables,
    replay,
)


def test_sequential_enumeration_with_integer_ties():
    # State 0 emits a high or low gas header with equal chance; the next state persists.
    prob = np.zeros((3, 2, 3))
    prob[0, 0, 1] = prob[0, 1, 2] = 0.5
    prob[1, 0, 1] = prob[2, 1, 2] = 1
    kernel = dict(prob=prob, used=np.array([0, 2]), limit=np.array([2, 2]))
    exact = integer_wait(kernel)
    np.testing.assert_array_equal(exact(2, 80), [80, 70, 90])
    # After a low header price 70 falls to 62; after a high header price 90 we stop.
    assert exact(3, 80)[0] == 76
    waits, f = policy_tables(kernel)
    for k in range(2, 6):
        assert np.all(abs(waits[k - 1] * 80 - exact(k, 80)) <= sum(f**j for j in range(k - 1)))

    neutral = dict(
        prob=np.ones((1, 1, 1)),
        used=np.array([1]),
        limit=np.array([2]),
        cuts1=np.array([]),
        cuts2=np.empty((1, 0)),
    )
    blocks = pd.DataFrame(
        dict(block_number=np.arange(8), base_fee_per_gas=80, gas_used=1, gas_limit=2)
    )
    decisions, fallback = replay(blocks, np.arange(4), np.zeros((7, 2)), neutral)
    np.testing.assert_array_equal(decisions.offset, [1] * 4)
    assert fallback == 4
