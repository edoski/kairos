import numpy as np
import pytest

from experiments.math_exp.control_exp.end_to_end.laurent import GAS, quote, thresholds


def market(capacity=GAS, floor=2, base=8, ratio=1_000_000):
    # h=5, exact historical donor blocks 1..5, with constant base in forecast.
    return np.tile([base, base, 2 * GAS, GAS, capacity, floor, ratio], (12, 1))


def tx(sender, nonce, tip, *, gas=GAS, cap=1000, arrived=0, mined=-1):
    return [sender, nonce, gas, tip, cap, arrived, 12, mined, arrived]


def threshold(rows, b):
    return thresholds(np.array(rows, dtype="int64").reshape((-1, 9)), b, [5], donors=1)[0, 0]


def explicit(rows, bid, floor, capacity, ratio, base=8):
    # Independent reference, includes the focal transfer as an actual queue member.
    pending = rows.copy() + [tx(1_000, 0, bid)]
    floor_nonce = {t[0]: min(r[1] for r in pending if r[0] == t[0]) for t in pending}
    for _ in range(5):
        room = capacity
        while room >= GAS:
            eligible = [
                (min(t[3], t[4] - base), -i, t)
                for i, t in enumerate(pending)
                if t[1] == floor_nonce[t[0]] and t[2] <= room and min(t[3], t[4] - base) >= floor
            ]
            if not eligible:
                break
            _, _, nxt = max(eligible)
            if nxt[0] == 1000:
                return True
            room -= max(GAS, nxt[2] * ratio // 1_000_000)
            floor_nonce[nxt[0]] += 1
            pending.remove(nxt)
    return False


def test_threshold_matches_explicit_focal_insertion_with_nonce_release_and_replacements():
    rng = np.random.default_rng(59)
    for _ in range(60):
        rows = [
            tx(
                j,
                i,
                int(rng.integers(16)),
                gas=GAS * int(rng.integers(1, 3)),
                cap=int(rng.integers(8, 28)),
            )
            for j in range(6)
            for i in range(4)
        ]
        rows += [tx(0, 0, 14)]  # alternative hash, same sender and nonce
        floor, room, ratio = int(rng.integers(4)), int(rng.integers(1, 3)) * GAS, 650000
        target = threshold(rows, market(room, floor, ratio=ratio))
        for q in range(16):
            assert explicit(rows, q, floor, room, ratio) == (q >= target)


def test_current_and_donated_future_predicates():
    assert threshold([], market()) == 2
    assert threshold([tx(j, 0, 30, cap=11) for j in range(5)], market()) == 4
    # A mined nonce zero anchors the head at one. Nonce two cannot enter by itself.
    rows = [tx(0, 0, 0, mined=0)] + [tx(0, i, 25) for i in range(2, 8)]
    assert threshold(rows, market()) == 2
    # Replacements cannot consume two slots for one nonce.
    assert threshold([tx(0, 0, 25) for _ in range(9)], market()) == 2
    # Lower bidder releases more valuable descendants; fresh transfer beats its lowest predecessor.
    rows = [tx(0, j, 5 if j == 0 else 20) for j in range(5)]
    assert threshold(rows, market()) == 6
    # No room in any block, including at the deadline.
    assert threshold([], market(capacity=GAS - 1)) > 4_580_902_140
    assert quote([2, 4, 8, 2**60], 1.0, cap=6) == (6, 0.5, False)
    assert quote([2, 4, 8, 2**60], 0.5, cap=6) == (4, 0.5, True)
    # Donor transaction broadcasts later than its donor's first block.
    # It cannot overtake the focal transaction in block one (even if it later fills slots).
    rows = [tx(j, 0, 11, arrived=2, mined=2) for j in range(9)]
    assert threshold(rows, market()) == 2
    # Real future beyond the decision cannot affect a quote.
    b = market()
    before = threshold(rows, b)
    b[6:, 4] = 0
    assert threshold(rows + [tx(55, 0, 95, arrived=6)], b) == before
    with pytest.raises(ValueError):
        thresholds(np.empty((0, 9), int), b, [1], donors=1)
