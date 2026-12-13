import itertools

import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.end_to_end.rolling import (
    PERCENTILES,
    _quantile,
    forward_quotes,
    policy_rows,
)


def test_quantile_certificate_covers_unknown_type_and_fee():
    tips = [2, 5, 5, 5, 10]
    for p, missing in itertools.product(PERCENTILES, range(4)):
        lower = _quantile(tips, p, extra_low=missing)
        upper = _quantile(tips, p, extra_high=missing)
        for number_in_class in range(missing + 1):
            for extra in itertools.product((0, 3, 5, 20, 100000), repeat=number_in_class):
                actual = _quantile(sorted([*tips, *extra]), p)
                assert lower <= actual and (upper is None or actual <= upper)
    assert _quantile([1, 4], 50) == 3
    assert _quantile([], 50) is None
    assert _quantile(tips, 50, extra_low=2) == _quantile(tips, 50, extra_high=2) == 5


def test_cascade_and_percentile_fallback_only_visit_closed_parents():
    h = np.arange(100, 107)
    quotes = pd.DataFrame({"parent_height": h})
    for p in PERCENTILES:
        quotes[f"p{p}_exact_wei"] = [None, 0, None, 30, None, 50, None]
        quotes[f"p{p}_sample_wei"] = [10, 0, 3, 30, None, 50, None]
    frame = forward_quotes(quotes)
    assert frame.p50_wei.tolist() == [0, 0, 0, 30, 30, 50, 50]
    assert frame.p50_source_height.tolist() == [-1, 101, 101, 103, 103, 105, 105]
    heads = pd.DataFrame({"parent_block": h})
    # K=5 on parent 100 stays, heads 4,3,2 advance to parent 103.
    for k in (5, 4, 3, 2):
        heads[f"action_k{k}"] = 0 if k == 5 else k - 1
    rows = policy_rows([100], frame, heads)
    assert rows.submit_step.item() == 4
    assert rows.tip_p50_wei.item() == 30
    assert rows.immediate_p50_wei.item() == 0
    quotes.loc[quotes.parent_height >= 104, "p50_exact_wei"] = 9999
    heads.loc[heads.parent_block >= 104, "action_k4"] = 0
    pd.testing.assert_frame_equal(rows, policy_rows([100], forward_quotes(quotes), heads))


def test_reconstruction_uses_only_visible_aligned_type2_comparables(tmp_path):
    import hashlib
    import json
    from zipfile import ZipFile

    from experiments.math_exp.control_exp.end_to_end.rolling import reconstruct_day

    day = "2026-07-07"
    data = pd.DataFrame(
        [
            # Matched first parent. Type 0 is omitted from the comparable class.
            (100, 100000, 90000, 21000, 2, 10, 102, "A"),
            (100, 100000, 100700, 21000, 2, 7, 120, "B"),
            (100, 100000, 100200, 21000, 0, 0, 0, "C"),
            (100, 100000, 100200, 31000, 2, 99, 200, "D"),
            # One visible quote, one future arrival, one incompatible header timestamp.
            (101, 112000, 90000, 21000, 2, 20, 120, "E"),
            (101, 112000, 113001, 21000, 2, 99, 200, "F"),
            (101, 112001, 112100, 21000, 2, 99, 200, "G"),
        ],
        columns=[
            "included_at_block_height",
            "included_block_timestamp_ms",
            "timestamp_ms",
            "gas",
            "tx_type",
            "gas_tip_cap",
            "gas_fee_cap",
            "hash",
        ],
    )
    archive = tmp_path / f"{day}.csv.zip"
    with ZipFile(archive, "w") as stream:
        stream.writestr(f"{day}.csv", data.to_csv(index=False))
    audit = dict(
        day=day,
        scope="full_day",
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        counts=dict(duplicate_hash=0, wrong_or_missing_chain=0, invalid_hash=0),
    )
    (tmp_path / "full_audit.json").write_text(json.dumps(audit))
    (tmp_path / "phase3_rpc_roster.json").write_text(
        json.dumps(
            {
                "result": {
                    "number": hex(100),
                    "timestamp": hex(100),
                    "baseFeePerGas": hex(100),
                    "transactions": list("ABCD"),
                }
            }
        )
    )
    blocks = pd.DataFrame(
        {"timestamp": [100, 112], "base_fee_per_gas": [100, 100], "tx_count": [4, 3]},
        index=[100, 101],
    )
    rows, provenance = reconstruct_day(tmp_path, day, blocks)
    quotes = forward_quotes(rows)
    assert provenance["matched_rpc_hashes"] == 4
    assert quotes.tx_matched.tolist() == [4, 1]
    assert quotes.tip_sample_n.tolist() == [2, 1]
    assert quotes.p50_wei.tolist() == [5, 5]
    assert quotes.p50_observed_wei.tolist() == [5, 20]
    restricted, _ = reconstruct_day(tmp_path, day, blocks, nonbinding=True)
    assert restricted.tip_sample_n.tolist() == [1, 1]
    assert forward_quotes(restricted).p50_wei.tolist() == [7, 7]
