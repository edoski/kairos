"""Structural tests for the temporal experiment's training boundaries and information set."""

import json

import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.paper_ml_features import feature_names, features
from experiments.math_exp.control_exp.paper_ml_prototypes import inputs
from experiments.math_exp.control_exp.temporal_bellman import data


def test_future_suffix_and_features_match_closed_parent():
    n = np.arange(132, dtype=np.int64)
    blocks = pd.DataFrame(
        dict(
            block_number=1000 + n,
            timestamp=1_700_000_000 + n * 12,
            base_fee_per_gas=100_000_000 + n,
            gas_used=(n * 17) % 512,
            gas_limit=513,
            tx_count=n % 7,
            effective_priority_fee_per_gas_p50=n,
            effective_priority_fee_per_gas_p90=n + 2,
        )
    )
    seq, static = data.network_inputs(blocks)
    h = 104
    raw = features(blocks, [h])[0]
    names = feature_names()
    for i, key in enumerate(data.SEQ_NAMES):
        assert seq[h, i] == raw[names.index(key)]
    np.testing.assert_array_equal(
        static[h, :6], [raw[names.index(k)] for k in data.STATIC_NAMES[:6]]
    )
    np.testing.assert_array_equal(static[h, 6:], inputs(blocks, [h])[0, -4:])
    altered = blocks.copy()
    altered.loc[h + 1 :, "gas_used"] = 512
    altered.loc[h + 1 :, "timestamp"] += 3
    altered.loc[h + 1 :, "base_fee_per_gas"] *= 10
    changed, later = data.network_inputs(altered)
    for lookback in (20, 50, 100):
        np.testing.assert_array_equal(
            changed[h - lookback + 1 : h + 1], seq[h - lookback + 1 : h + 1]
        )
    np.testing.assert_array_equal(later[: h + 1], static[: h + 1])
    assert np.any(changed[h + 1] != seq[h + 1])


def test_fold_boundaries_and_disjoint_history(monkeypatch):
    rows = np.arange(100, 4100)
    monkeypatch.setattr(data, "paper_origins", lambda blocks, role: rows)
    parts = data.folds(None)
    assert list(parts) == ["fold1", "fold2", "development"]
    for i, (train, evaluation) in enumerate(parts.values(), 1):
        np.testing.assert_array_equal(train, rows[: 1000 * i])
        np.testing.assert_array_equal(evaluation, rows[1000 * i + 200 : 1000 * (i + 1)])
        assert train[-1] + 5 < evaluation[0] - 100


def test_heldout_requires_intact_temporal_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "OUTPUT", tmp_path)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="role"):
        data.read_role("validation")
    with pytest.raises(RuntimeError, match="freeze"):
        data.read_role("testing")
    (tmp_path / "weights.pt").write_bytes(b"tampered")
    (tmp_path / "freeze.json").write_text(
        json.dumps(dict(winner="model", sha256={"weights.pt": "abc"}))
    )
    with pytest.raises(RuntimeError, match="Changed file"):
        data.read_role("testing")
