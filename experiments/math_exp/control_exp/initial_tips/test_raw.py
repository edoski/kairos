"""Small adversarial fixture for the historical one-block risk set."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

from experiments.math_exp.control_exp.initial_tips import raw


def _example(with_rival=True):
    blocks = pd.DataFrame(
        dict(timestamp=[7188, 7200, 7212, 7224], tx_count=10, base_wei=100, next_base_wei=100),
        index=[100, 101, 102, 103],
    )
    blocks["cutoff_ms"] = 1000 * (blocks.timestamp + 1)
    now = blocks.at[101, "cutoff_ms"]

    def tx(name, sender, lag=0, nonce=0, height=0, cap=250, gas=21000):
        return dict(
            tx_hash=name,
            sender=sender,
            observed_ms=now + lag,
            nonce=nonce,
            gas=gas,
            tip_cap=10,
            fee_cap=cap,
            tx_type=2,
            data_size=0,
            zero_value=False,
            self_transfer=False,
            included_at_block_height=height,
            included_block_timestamp_ms=int(blocks.at[height, "timestamp"]) * 1000 if height else 0,
        )

    records = [
        tx("late", "A", -1, height=103),
        tx("hit", "B", height=102),
        tx("pending", "C", -12000),
        tx("spent", "D", -500, height=101),
        tx("amb1", "E"),
        tx("amb2", "E"),
        tx("old_day", "F"),
        tx("clipped", "G", cap=107),
        tx("invalid", "H", cap=99),
        tx("initial", "I"),
        tx("gap", "D", nonce=2),
        tx("big", "J", gas=50000),
    ]
    if with_rival:
        records.append(tx("replacement", "I", 1, height=102))
    return pl.DataFrame(records), blocks


def _extract_sample(with_rival, rosters):
    events, blocks = _example(with_rival)
    aligned, _ = raw._align(events, blocks, rosters)
    state = raw._replay(aligned, blocks, 0)
    expected = {
        101: dict(observed_hashes=11, sender_nonce_groups=10, type2_hashes=11, cutoff_ms=7201000)
    }
    rows, counts = raw._risk(state, blocks, [101], expected)
    assert counts.type2_gas21000.item() == 10 and counts.first_cutoff.item() == 9
    return raw._versions(rows, aligned, {("F", 0)}, blocks, rosters).set_index("tx_hash")


def test_no_lookahead_and_version_identity():
    rows = _extract_sample(True, {})
    base = _extract_sample(False, {})
    pd.testing.assert_frame_equal(
        rows.loc[:, :"initial"].sort_index(), base.loc[:, :"initial"].sort_index()
    )
    assert rows.at["initial", "initial"] and rows.at["initial", "alternative"]
    assert rows.at["initial", "y"] == 0 and rows.at["initial", "other_won"]
    assert np.isnan(base.at["initial", "y"])
    assert rows.at["late", "y"] == 0 and rows.at["hit", "y"] == 1
    assert rows.at["hit", "age_ms"] == 0 and rows.at["hit", "wide_cap"]
    assert rows.at["clipped", "effective_tip_wei"] == 7 and rows.at["clipped", "clipped"]
    assert pd.isna(rows.at["invalid", "effective_tip_wei"])
    assert not rows.at["invalid", "fee_admissible"]
    assert not rows.at["old_day", "initial"]
    assert rows.at["gap", "nonce_status"] == "after_observed_gap"
    assert not rows.at["amb1", "initial"] and rows.at["amb2", "timestamp_tie"]
    assert {"spent", "pending", "big", "replacement"}.isdisjoint(rows.index)


def test_complete_roster_closes_unknown_and_rejects_contradiction():
    rosters = {102: {"hit", "replacement"}}
    rows = _extract_sample(True, rosters)
    assert rows.at["clipped", "basis"] == "roster_miss"
    assert rows.at["hit", "basis"] == "roster_hit"
    with pytest.raises(AssertionError):
        _extract_sample(True, {102: {"replacement"}})
