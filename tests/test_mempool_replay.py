"""Casi temporali: l'arrivo, il blocco e l'esito hanno disponibilità distinte."""

import pytest

from experiments.math_exp.control_exp import mempool_replay as replay
from tests.test_mempool_audit import archive, transaction


def tx(name, observed, nonce=0, sender="alice", **changes):
    values = dict(
        tx_hash=name,
        sender=sender,
        nonce=nonce,
        observed_ms=observed,
        gas=21000,
        tip_cap=2**80 + 1,
        fee_cap=2**100 + 1,
        tx_type=2,
    )
    return replay.ObservedTx(**(values | changes))


def engine(arrivals, inclusions=(), *, latency=1000, ttl=100000, warmup=0):
    return replay.MempoolReplay(
        [(t.observed_ms, t) for t in arrivals],
        inclusions,
        latency_ms=latency,
        ttl_ms=ttl,
        start_ms=1000,
        warmup_ms=warmup,
    )


def test_cutoff_inclusive_and_no_future_arrival():
    r = engine([tx("at", 2000), tx("after", 2001, sender="bob")])
    result = r.advance(1, 1000)
    assert result["cutoff_ms"] == 2000
    assert set(r.pending) == {"at"}
    assert r.audit_sample()[0]["tip_cap"] == 2**80 + 1


def test_block_receipt_removes_all_same_nonce_alternatives():
    r = engine(
        [tx("a", 1000), tx("b", 1001), tx("next", 1002, nonce=1)], [(3000, (2, "a", "alice", 0))]
    )
    before = r.advance(1, 2000)
    assert before["observed_hashes"] == 3
    assert before["sender_nonce_groups"] == 2
    assert before["alternative_hashes"] == 1
    after = r.advance(2, 3000)
    assert set(r.pending) == {"next"}
    assert after["nonce_contiguous_from_lower_bound_groups"] == 1
    assert after["executability_uncertain_groups"] == 1


@pytest.mark.parametrize("arrival", [3999, 4000, 4001])
def test_negative_delay_and_tie_never_resurrect_included_nonce(arrival):
    r = engine([tx("late", arrival)], [(3000, (2, "late", "alice", 0))])
    r.advance(2, 3000)
    r.advance(3, 5000)
    assert not r.pending
    assert r.counts["arrival_nonce_already_consumed"] == (arrival >= 4000)


def test_expiry_is_age_rule_not_failure_and_warmup_does_not_reset_state():
    r = engine([tx("old", 1000), tx("fresh", 2500, sender="bob")], ttl=2000, warmup=3000)
    first = r.advance(1, 1999)
    assert not first["warmup_complete"]
    assert first["observed_hashes"] == 2
    second = r.advance(2, 2000)
    assert set(r.pending) == {"fresh"}
    assert second["expired_by_ttl"] == 1
    assert r.advance(3, 3000)["warmup_complete"]


def test_missing_nonce_anchor_and_observed_gap_remain_uncertain():
    r = engine(
        [tx("gap", 2100, nonce=3), tx("no-anchor", 2100, sender="bob")],
        [(1000, (1, "prior", "alice", 0))],
    )
    result = r.advance(2, 3000)
    assert result["nonce_observed_gap_groups"] == 1
    assert result["nonce_no_anchor_groups"] == 1
    assert result["executability_uncertain_groups"] == 2


def test_changing_future_events_does_not_change_past_state():
    current = tx("current", 1000)
    a = engine([current, tx("future", 9000)], [(8000, (3, "current", "alice", 0))])
    b = engine([current, tx("other", 20000, fee_cap=1)], [(30000, (5, "current", "alice", 0))])
    assert a.advance(1, 2000) == b.advance(1, 2000)
    assert a.audit_sample() == b.audit_sample()


def test_csv_future_outcomes_do_not_select_the_pending_sample(tmp_path):
    from experiments.math_exp.control_exp.mempool_audit import PilotStore

    start = 1784419200000
    blocks = {10: start + 1000, 11: start + 13000, 12: start + 25000}
    store = PilotStore(tmp_path / "pilot")
    snapshots = []
    for future_height, future_time in [("11", start + 13000), ("12", start + 25000), ("0", 0)]:
        rows = [
            transaction(
                timestamp_ms=str(start + 1500),
                nonce="1",
                gas_tip_cap=str(2**80 + 1),
                included_at_block_height=future_height,
                included_block_timestamp_ms=str(future_time),
            )
        ]
        with replay.chronological_events(archive(tmp_path, rows), blocks, store=store) as (a, i, _):
            r = replay.MempoolReplay(
                a(), i(), latency_ms=1000, ttl_ms=60000, start_ms=start, warmup_ms=0
            )
            snapshots.append((r.advance(10, start + 1000), r.audit_sample()))
    assert snapshots[0] == snapshots[1] == snapshots[2]
    assert not list(store.directory.glob("phase2-*"))


def test_unaligned_outcome_is_quarantined_without_dropping_arrival(tmp_path):
    from experiments.math_exp.control_exp.mempool_audit import PilotStore

    store = PilotStore(tmp_path / "pilot")
    start = 1784419200000
    rows = [transaction(included_at_block_height="123", included_block_timestamp_ms=str(start + 1))]
    with replay.chronological_events(archive(tmp_path, rows), {123: start}, store=store) as (
        a,
        i,
        audit,
    ):
        assert len(list(a())) == 1
        assert list(i()) == []
        assert audit["counts"]["quarantined_outcome"] == 1


def test_unsorted_csv_produces_ordered_events_and_preserves_all_types(tmp_path):
    from experiments.math_exp.control_exp.mempool_audit import PilotStore

    store = PilotStore(tmp_path / "pilot")
    rows = [transaction(2, tx_type="4"), transaction(1, timestamp_ms="1784419200001")]
    with replay.chronological_events(
        archive(tmp_path, rows), {123: 1784419200000}, store=store
    ) as (a, i, audit):
        arrivals = list(a())
        assert [t for t, _ in arrivals] == sorted(t for t, _ in arrivals)
        assert {tx.tx_type for _, tx in arrivals} == {2, 4}
        assert len(list(i())) == 2
        assert audit["counts"]["negative_delay"] == 2


def test_duplicate_hash_stops_and_cleans_temporary_database(tmp_path):
    from experiments.math_exp.control_exp.mempool_audit import PilotStore

    store = PilotStore(tmp_path / "pilot")
    with (
        pytest.raises(ValueError, match="duplicato"),
        replay.chronological_events(
            archive(tmp_path, [transaction(), transaction()]), {123: 1784419200000}, store=store
        ),
    ):
        pass
    assert not list(store.directory.glob("phase2-*"))


@pytest.mark.parametrize("blocks", [{}, {1: 1000, 3: 3000}, {1: 2000, 2: 1000}])
def test_reject_missing_or_out_of_order_blocks(blocks):
    with pytest.raises(ValueError):
        replay.validate_blocks(blocks)


def test_reject_backward_origin_and_future_inclusion():
    r = engine([])
    r.advance(2, 1000)
    with pytest.raises(ValueError, match="ordine"):
        r.advance(1, 1000)
    r = engine([], [(1000, (10, "future-height", "alice", 0))])
    with pytest.raises(ValueError, match="futura"):
        r.advance(1, 1000)
