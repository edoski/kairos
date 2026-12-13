import pandas as pd
import pytest

from experiments.math_exp.control_exp.version_validation.histories import (
    observations,
    versions_and_episodes,
)


def episode(seen, winner=None, height=103, use_receipt=False, empty=False, cancel=None):
    heights = range(100, 110)
    blocks = pd.DataFrame(
        dict(
            timestamp=[12 * i for i in range(10)],
            base_wei=100,
            next_base_wei=102,
            cutoff_ms=[12_000 * i + 1000 for i in range(10)],
            tx_count=0 if empty else 2,
            day="2026-07-06",
        ),
        index=heights,
    )
    rows = []
    for rank, t in enumerate(seen):
        tx = chr(97 + rank)
        won = tx == winner
        rows.append(
            dict(
                group="s:1",
                chain_id=1,
                **{"from": "s"},
                nonce=1,
                tx_hash=tx,
                observed_ms=t,
                q_wei=10 + rank * 20,
                fee_cap=119 if rank == 0 else 1000,
                gas_price=119,
                gas=21000,
                tx_type=2,
                to="s" if tx == cancel else "recipient",
                value="0" if tx == cancel else "41",
                data_size=0,
                included_at_block_height=height if won else 0,
                included_block_timestamp_ms=(height - 100) * 12_000 if won else 0,
                source_day="2026-07-06",
            )
        )
    r = {}
    if use_receipt:
        q = rows[ord(winner) - 97]["q_wei"]
        price = 100 + q
        r = {
            winner: dict(
                group="s:1",
                confirmed_height=height,
                block_hash="block",
                receipt_gas_used=21000,
                receipt_price_wei_per_gas=price,
                receipt_tip_wei_per_gas=q,
                receipt_gas_cost_wei=21000 * price,
                receipt_gas_tip_wei=21000 * q,
                receipt_status=1,
                signed_q=q,
                signed_cap=rows[ord(winner) - 97]["fee_cap"],
            )
        }
    rosters = {height: {winner}} if winner else {}
    v, ep = versions_and_episodes(pd.DataFrame(rows), blocks, rosters, r)
    bumps, risk = observations(v, ep, blocks, {100}, rosters)
    return ep, bumps, risk


@pytest.mark.parametrize(("winner", "expected"), [("a", "old"), ("b", "new")])
def test_winner_is_paid_once(winner, expected):
    ep, _, risk = episode([1500, 12500], winner, use_receipt=True)
    assert risk.iloc[0].outcome5 == expected
    assert risk.iloc[0].outcome1 == "none"
    assert risk.iloc[1].outcome1 == expected
    assert ep.receipt_gas_cost_wei.tolist() == [21000 * (110 if winner == "a" else 130)]
    assert "receipt_gas_cost_wei" not in risk


def test_absence_and_missing_receipt():
    ep, _, risk = episode([1500, 12500], winner="b", height=106)
    assert (risk.outcome5 == "none").all()
    assert ep.receipt_gas_cost_wei.isna().all()
    assert ep.signed_price_wei_per_gas.iloc[0] == 130
    assert episode([1500, 12500], empty=True)[2].outcome5.eq("none").all()
    assert episode([1500, 12500])[2].outcome5.eq("unknown").all()


def test_simultaneous_versions_preserved_and_excluded_from_direction():
    ep, bumps, risk = episode([1500, 12500, 12500], winner="c")
    assert ep.versions.tolist() == [3]
    assert bumps.ambiguous.all()
    assert risk.empty


def test_future_arrival_is_only_an_outcome_at_preceding_cutoff():
    _, bumps, risk = episode([1500, 12500, 24000], winner="c", height=104)
    first, second = bumps.iloc[0], bumps.iloc[1]
    assert first.visible_versions == 2 and first.outcome5 == "other"
    assert second.visible_versions == 3 and second.outcome5 == "new"
    assert risk.iloc[0].first_seen_ms == 1500 and len(risk) == 3


def test_later_cancellation_and_unobserved_acceptance():
    _, bumps, risk = episode([1500, 12500, 23000], winner="c", height=104, cancel="c")
    assert bumps.outcome5.eq("cancel").all()
    assert risk.iloc[0].visible_versions == 2
    assert risk.iloc[0].same_transfer
    assert not bumps.iloc[1].same_transfer
    # The third hash arrives in the future: removing it cannot affect this cutoff's features.
    before = episode([1500, 12500], height=104)[2].iloc[0]
    features = [
        "prev_hash",
        "tx_hash",
        "visible_versions",
        "age_ms",
        "wide_cap",
        "q_wei",
        "prev_q_wei",
    ]
    assert risk.iloc[0][features].equals(before[features])
