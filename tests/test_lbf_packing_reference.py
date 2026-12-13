import math

import numpy as np
import pytest

from experiments.math_exp.control_exp.end_to_end.laurent import GAS, thresholds
from experiments.math_exp.control_exp.laurent_benchmark.historical_fixed_order import (
    fixed_order_probability,
    historical_checks,
)


def test_historical_fixed_order_capacity_and_poisson_thinning():
    # A pending head occupying the full gas limit can leave space after execution.
    queue = [(15, 2 * GAS, GAS), (8, GAS, GAS)]
    assert fixed_order_probability(queue, 2 * GAS, [8], [1], 2) == pytest.approx(1 - math.exp(-2))
    # If the head can never fit, the *fixed-order* model cannot skip it.
    assert fixed_order_probability(queue, GAS, [8], [1], 2) == 0
    result = historical_checks()
    assert abs(result["standardized_difference"]) < 4


def explicit_dynamic_inclusion(visible, donor, bid, blocks):
    # Independent reference, with the focal transaction physically in the queue.
    all_rows = visible + donor
    target = len(all_rows)
    pool = dict(enumerate(all_rows + [[1000, 0, GAS, bid, 10**9, 0, 9, -1, 0]]))
    # All generated senders start at known nonce zero.
    next_nonce = {t[0]: 0 for t in pool.values()}
    base = int(blocks[5, 1])
    limit = int(blocks[5, 2])
    for step in range(1, 6):
        _, _, donor_limit, used, capacity, floor, ratio = map(int, blocks[step])
        room = capacity * limit // donor_limit
        while pool:
            eligible = []
            for key, row in pool.items():
                sender, nonce, gas, tip, cap, *_, available = row
                if key >= len(visible) and key != target and available > step:
                    continue
                effective = min(tip, cap - base)
                if next_nonce[sender] == nonce and effective >= floor and gas <= room:
                    eligible.append((effective, -key))
            if not eligible:
                break
            _, negative_key = max(eligible)
            key = -negative_key
            if key == target:
                return True
            row = pool.pop(key)
            next_nonce[row[0]] += 1
            room -= max(GAS, row[2] * ratio // 1_000_000)
        used = used * limit // donor_limit
        gas_target = limit // 2
        change = base * abs(used - gas_target) // gas_target // 8
        base += max(1, change) if used > gas_target else -change
    return False


def test_multi_block_packing_meets_dynamic_inserted_transfer_at_its_fee_threshold():
    rng = np.random.default_rng(8156)
    distinct = set()
    for _ in range(50):
        blocks = np.tile([60, 60, 6 * GAS, 3 * GAS, 2 * GAS, 0, 800000], (7, 1))
        for step in range(1, 6):
            blocks[step, 3:] = [
                rng.integers(7) * GAS,
                rng.integers(4) * GAS,
                rng.integers(12),
                rng.choice([500000, 850000, 1000000]),
            ]
        visible, donor = [], []
        for sender in range(12):
            for nonce in [0, 1, 1, 2]:
                tip, cap = int(rng.integers(22)), int(rng.integers(55, 87))
                gas = int(rng.integers(1, 3)) * GAS
                if sender < 5:
                    # Broadcast after closure in the last donor step: visible at
                    # origin h=5 but never available as a donor future arrival.
                    visible.append([sender, nonce, gas, tip, cap, 5, 10, -1, 6])
                else:
                    release = int(rng.integers(1, 6))
                    donor.append([sender, nonce, gas, tip, cap, release, 10, 5, release])
        minimal = thresholds(visible + donor, blocks, [5], donors=1)[0, 0]
        for bid in range(24):
            assert explicit_dynamic_inclusion(visible, donor, bid, blocks) == (bid >= minimal)
        distinct.add(minimal)
    assert len(distinct) >= 8
