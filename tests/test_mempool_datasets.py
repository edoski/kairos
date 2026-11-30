"""Le feature al cutoff e le etichette di h+1 hanno tempi diversi."""

from experiments.math_exp.control_exp import mempool_datasets as data
from experiments.math_exp.control_exp import mempool_replay as replay


def transaction(**changes):
    return replay.ObservedTx("a", "alice", 0, 1000, 21000, 0, 200, 2)._replace(**changes)


def block(height, timestamp, base=100, gas_used=0):
    return {
        "block_number": height,
        "timestamp": timestamp,
        "base_fee_per_gas": base,
        "gas_used": gas_used,
        "gas_limit": 60_000_000,
        "tx_count": int(gas_used > 0),
        "effective_priority_fee_per_gas_p50": 0,
        "effective_priority_fee_per_gas_p90": 0,
    }


def tables(txs, events=(), roster=None, receipt_status=None):
    return next(
        data.iter_tables(
            lambda: ((tx.observed_ms, tx) for tx in txs),
            lambda: iter(events),
            {1: block(1, 2), 2: block(2, 14, 88, 21000)},
            [1],
            {} if roster is None else {2: roster},
            {"a": receipt_status},
            start_ms=1000,
            latency_ms=1000,
            ttl_ms=60000,
            warmup_ms=0,
        )
    )


def test_future_changes_only_the_label():
    market, [row], _ = tables([transaction()], [(14000, (2, "a", "alice", 0))])
    market2, [row2], _ = tables([transaction(), transaction(tx_hash="b", observed_ms=3001)])
    assert market == market2
    assert {k: v for k, v in row.items() if not k.startswith("outcome_")} == {
        k: v for k, v in row2.items() if not k.startswith("outcome_")
    }
    assert row["outcome_included_next"] == 1
    assert row2["outcome_included_next"] is None


def test_empty_percentile_and_zero_offer_are_distinct():
    market, [row], _ = tables([transaction()])
    assert market["parent_tip_p50_wei"] is None
    assert market["next_base_fee_wei"] == 88
    assert market["type2_tip_p50_hash_wei"] == row["effective_tip_wei"] == 0


def test_alternatives_and_inadmissible_cap():
    market, rows, _ = tables([transaction(), transaction(tx_hash="b", gas=50000, fee_cap=87)])
    assert market["type2_gas_group_upper_sum"] == 50000
    assert market["sender_nonce_groups"] == 1
    assert market["type2_fee_inadmissible_share"] == 0.5
    assert rows[1]["fee_admissible"] is False
    assert rows[1]["effective_tip_wei"] is None


def test_quantiles_preserve_large_integers_and_weights():
    assert data.quantile([(2**80 + 1, 1), (2**80 + 3, 1)], 50) == 2**80 + 1
    assert data.quantile([(1, 1), (9, 3)], 50) == 9
    assert data.quantile([], 50) is None


def test_complete_absence_nonce_alternative_and_revert():
    _, [negative], _ = tables([transaction()], roster={"b"})
    _, [alternative], _ = tables([transaction()], [(14000, (2, "b", "alice", 0))])
    _, [reverted], _ = tables([transaction()], roster={"a"}, receipt_status=0)
    assert negative["outcome_included_next"] == 0
    assert negative["outcome_complete_block"]
    assert alternative["outcome_included_next"] == 0
    assert alternative["outcome_same_nonce_other_included"]
    assert reverted["outcome_included_next"] == 1
    assert reverted["outcome_receipt_status"] == 0
