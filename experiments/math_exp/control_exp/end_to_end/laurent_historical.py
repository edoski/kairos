"""Small independent PoW reference for §§6–7, exercised on a synthetic listener trace."""

from __future__ import annotations

import json

import numpy as np

from .laurent import ALPHAS, GAS, OUTPUT, SEED, quote


def scenario_thresholds(
    *,
    horizon_seconds,
    past_block_count,
    periods,
    limits,
    arrival_counts,
    past_gas,
    past_ratios,
    recent_prices,
    miner_floors,
    miner_shares,
    pending,
    delay_s,
    scenarios,
    seed,
):
    """Pending row = (sender, nonce, gas limit, gasprice); inputs as of time zero.

    Newly sampled transactions use distinct funded senders; the paper does not
    give a generative law for the addresses/nonces of new arrivals. Each pending
    chain begins at its lowest input nonce (callers must clean the pending set).
    """
    if (
        horizon_seconds <= 0
        or periods < 1
        or len(arrival_counts) != periods
        or not len(recent_prices)
        or not len(limits)
        or not len(past_ratios)
        or not len(past_gas)
        or min(past_gas) < GAS
        or min(past_ratios) <= 0
        or max(past_ratios) > 1
        or min(limits) < GAS
        or scenarios < 1
        or delay_s < 0
        or min(miner_shares) < 0
        or not np.isclose(sum(miner_shares), 1)
    ):
        raise ValueError("Invalid calibrated distributions")
    rng = np.random.default_rng(seed)
    block_limit = int(np.median(limits))
    rank = np.exp(-0.01 * np.arange(len(recent_prices)))
    rank /= rank.sum()  # discrete, truncated exponential on most-recent-first ranks
    impossible = 2**62
    out = []
    for _ in range(scenarios):
        count = max(0, round(rng.normal(np.mean(arrival_counts), np.std(arrival_counts))))
        gas = rng.choice(past_gas, count)
        prices = rng.choice(recent_prices, count, p=rank)
        delays = rng.uniform(0, horizon_seconds, count)
        # Negative IDs form a separate namespace for generated transactions.
        queue = [(*row, 0.0) for row in pending] + [
            (-1 - j, 0, g, p, t)
            for j, (g, p, t) in enumerate(zip(gas, prices, delays, strict=True))
        ]
        gc = np.maximum(GAS, np.rint([r[2] for r in queue] * rng.choice(past_ratios, len(queue))))
        blocks = np.sort(rng.uniform(0, horizon_seconds, rng.poisson(past_block_count / periods)))
        floors = rng.choice(miner_floors, len(blocks), p=miner_shares)
        done = set()
        heads = {}
        for sender, nonce, *_ in queue:
            heads[sender] = min(heads.get(sender, nonce), nonce)
        threshold = impossible
        for k, floor in enumerate(floors):
            cutoff = min(blocks[k], (blocks[k - 1] if k else 0) + delay_s)
            remaining = block_limit
            bound = impossible
            while remaining >= GAS:
                eligible = [
                    (row[3], -j, j)
                    for j, row in enumerate(queue)
                    if j not in done
                    and heads[row[0]] == row[1]
                    and row[3] >= floor
                    and row[4] <= cutoff
                    and row[2] <= remaining
                ]
                if not eligible:
                    break
                fee, _, j = max(eligible)
                bound = min(bound, fee + 1)
                done.add(j)
                heads[queue[j][0]] += 1
                remaining -= gc[j]
            threshold = min(threshold, floor if remaining >= GAS else max(floor, bound))
        out.append(threshold)
    return np.array(out, dtype=np.int64)


def synthetic_reference():
    config = dict(
        horizon_seconds=60,
        past_block_count=40,
        periods=10,
        limits=[2 * GAS] * 8,
        arrival_counts=[3, 7, 5, 8, 2, 6, 6, 4, 9, 4],
        past_gas=[GAS, 2 * GAS],
        past_ratios=[0.5, 1.0],
        recent_prices=[10, 20, 25, 5, 8],
        miner_floors=[1, 3],
        miner_shares=[0.7, 0.3],
        pending=[(0, 0, GAS, 5), (0, 1, GAS, 30), (1, 0, 2 * GAS, 12)],
        delay_s=2.5,
        scenarios=2500,
        seed=SEED,
    )
    thresholds = np.sort(scenario_thresholds(**config))
    quotes = [
        {"alpha": a, "price": q, "p_mc": p, "attainable": f}
        for a in ALPHAS
        for q, p, f in [quote(thresholds, a, 100)]
    ]
    # No-block scenarios prevent an arbitrarily high bid from guaranteeing success.
    no_block = scenario_thresholds(**(config | dict(past_block_count=0, scenarios=10)))
    assert np.all(no_block > 100)
    for result in quotes:
        if result["attainable"] and result["price"] > 0:
            assert (thresholds < result["price"]).mean() < result["alpha"]
    path = OUTPUT / "laurent/historical_synthetic.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "input": config,
                "results": quotes,
                "probability_at_cap": float((thresholds <= 100).mean()),
            },
            indent=2,
        )
        + "\n"
    )
    return quotes


if __name__ == "__main__":
    print(synthetic_reference())
