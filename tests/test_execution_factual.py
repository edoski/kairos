from types import SimpleNamespace

import pytest

from experiments.math_exp.control_exp.execution_audit.factual import cause


@pytest.mark.parametrize(
    ("winner", "height", "basis", "strict", "feed"),
    [
        ("v1", 101, "roster", "old", "old"),
        ("v2", 101, "receipt", "new", "new"),
        ("v3", 102, "roster", "other", "other"),
        ("v3", 103, "roster", "none", "none"),
        ("v2", 101, "feed_header", "unknown", "new"),
        ("v2", 103, "feed_header", "unknown", "none"),
        (None, 102, "roster", "unknown", "unknown"),
        ("v1", 100, "roster", "unknown", "unknown"),
    ],
)
def test_one_nonce_one_outcome(winner, height, basis, strict, feed):
    row = SimpleNamespace(
        prev_hash="v1", tx_hash="v2", winner_basis=basis, winner_hash=winner, winner_height=height
    )
    assert cause(row, 100, 102, canonical=True) == strict
    assert cause(row, 100, 102, canonical=False) == feed
