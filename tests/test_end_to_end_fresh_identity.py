from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.end_to_end.fresh_identity import bound_summary, fresh_day


def test_fresh_actual_bid_deadline_late_unknown_and_cost_bounds(tmp_path):
    day = "2026-07-20"
    blocks = pd.DataFrame(
        {
            "parent_height": np.arange(100, 111),
            "timestamp": np.arange(10, 21) * 12,
            "base_wei": 100,
            "next_base_wei": 100,
            "tx_count": 5,
        }
    )
    blocks["cutoff_ms"] = blocks.timestamp * 1000 + 1000
    t = blocks.cutoff_ms.iloc[1]
    # Horizon of parent 101 ends at 106. Rows exactly at cutoff belong to the previous observation.
    raw = pd.DataFrame(
        {
            "hash": list("abcdef"),
            "from": list("ABCDEF"),
            "nonce": 0,
            "chain_id": 1,
            "timestamp_ms": [t + 1, t + 1000, t + 500, t + 500, t, t + 1001],
            "tx_type": 2,
            "gas": 21000,
            "gas_tip_cap": 10,
            "gas_fee_cap": 1000,
            "included_at_block_height": [106, 107, 0, 101, 106, 106],
            "included_block_timestamp_ms": [192000, 204000, 0, 132000, 192000, 192000],
        }
    )
    with ZipFile(tmp_path / f"{day}.csv.zip", "w") as archive:
        archive.writestr(f"{day}.csv", raw.to_csv(index=False))
    result = fresh_day(
        day, blocks, pd.DataFrame({"parent_height": [101], "split": "test"}), tmp_path
    )
    assert set(result.tx_hash) == set("abcd")
    summary = bound_summary(result[~result.already_mined])
    assert summary["included"] == summary["missed"] == summary["unresolved"] == 1
    assert summary["inclusion_lower"] == 1 / 3 and summary["inclusion_upper"] == 2 / 3
    assert summary["mean_paid_lower"] == 110 / 3 and summary["mean_paid_upper"] == 220 / 3
