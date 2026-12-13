import sqlite3

import pandas as pd
import pytest

from experiments.math_exp.control_exp.execution_audit.pilot import SQL, coverage


def source_count(*, known5=18, ready=1, definition="near", n=20, parents=5, days=2):
    target = dict(
        active_slot=2,
        visible_versions=2,
        age_band=1,
        expensive=1,
        full=0,
        wide_cap=1,
        prev_q_wei=10_000_000,
        q_wei=20_752_041,
        prev_band=72,
        bid_band=75,
        delta_band=72,
        pct_band=5,
    )
    targets = pd.DataFrame(
        [
            dict(target, cell=1, policy="base", share_pp=22.33),
            dict(
                target,
                cell=2,
                policy="ramp_mix",
                share_pp=11.28,
                q_wei=17_782_794,
                bid_band=74,
                delta_band=71,
                pct_band=4,
            ),
        ]
    )
    rows = []
    for t in targets.to_dict("records"):
        for i in range(n):
            a = dict(
                {k: t[k] for k in target},
                route="test",
                clock="decision",
                chain_id=1,
                sender=t["policy"],
                nonce=i,
                cutoff_ms=1780282800000 + (i % parents % days) * 86400000 + (i % parents) * 12000,
                attempt_seq=i,
                parent_hash=str(i % parents),
                eligible_raise=1,
                resident=1,
                admission="accepted" if i else "rejected",
                ready_old=1,
                ready_new=ready,
                first_ready_offset={-1: -1, 0: 2, 1: 1}[ready],
                outcome1="none",
                outcome5="other" if i < known5 else "unknown",
            )
            a["q_wei"] += 1
            rows.extend(
                [
                    a,
                    dict(a, attempt_seq=i + 100, outcome5="new"),
                    dict(a, nonce=300 + i, cutoff_ms=1783296000000),
                ]
            )
    with sqlite3.connect(":memory:") as connection:
        targets.to_sql("targets", connection, index=False)
        pd.DataFrame(rows).to_sql("attempts", connection, index=False)
        counts = pd.read_sql_query(
            SQL.read_text(),
            connection,
            params=dict(route="test", clock="decision", definition=definition),
        )
    return targets, counts


def test_source_count_keeps_rejects_unknowns_and_deduplicates_before_outcomes():
    targets, counts = source_count()
    assert len(counts) == 6 and counts.n.eq(20).all() and counts.rejected.eq(1).all()
    assert counts.unknown5.eq(2).all() and counts.new5.eq(0).all()
    assert coverage(targets, counts).both_ge_10pp.all()
    targets.loc[1, "share_pp"] = 9.99
    assert not coverage(targets, counts).both_ge_10pp.any()
    with pytest.raises(ValueError):
        coverage(targets, pd.concat([counts, counts]))


@pytest.mark.parametrize(
    "case", [dict(known5=17), dict(n=19), dict(days=1), dict(parents=4), dict(definition="exact")]
)
def test_insufficient_evidence(case):
    assert not coverage(*source_count(**case)).both_ge_10pp.any()


def test_no_builder_observation_does_not_count_as_in_time():
    result = coverage(*source_count(ready=-1))
    assert result.both_ge_10pp.to_dict() == {"canonical": True, "node": True, "race": False}


def test_admission_does_not_imply_timely_arrival():
    _, delayed = source_count(ready=0)
    assert delayed.accepted_unavailable.eq(19).all() and delayed.accepted_ready.eq(0).all()
    assert delayed.one_block_late.eq(20).all()
    _, lost = source_count(ready=-1)
    assert lost.accepted_unknown.eq(19).all() and lost.one_block_late.eq(0).all()
