"""Verifica dei confini di informazione, delle unità e delle quattro etichette."""

import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.paper_ml_features import (
    feature_names,
    features,
    future_fullness,
)
from kairos.temporal import _forming_child_base_fee


def _blocks():
    n = np.arange(60)
    return pd.DataFrame(
        {
            "block_number": n + 100,
            "gas_used": n * 100,
            "gas_limit": 6001,
            "base_fee_per_gas": (1 + n) * 10_000_000,
            "tx_count": n,
            "timestamp": 1_700_000_000 + n * 12,
            "effective_priority_fee_per_gas_p50": n * 1000,
            "effective_priority_fee_per_gas_p90": n * 5000,
        }
    )


def test_values_alignment_and_closed_history():
    blocks = _blocks()
    h = 35
    names = feature_names()
    assert len(names) == len(set(names)) == 70
    data = features(blocks, [h])
    assert data.dtype == np.float32
    row = dict(zip(names, data[0], strict=True))
    full = 2 * blocks.gas_used / blocks.gas_limit
    assert row["fullness"] == pytest.approx(full[h])
    assert row["fullness_lag19"] == pytest.approx(full[h - 19])
    assert row["fullness_mean20"] == pytest.approx(full[h - 19 : h + 1].mean())
    assert row["fullness_std4"] == pytest.approx(full[h - 3 : h + 1].std(ddof=0))
    assert row["log_tip_p90_lag8"] == pytest.approx(
        np.log1p(blocks.effective_priority_fee_per_gas_p90[h - 8])
    )
    child = _forming_child_base_fee(
        blocks.base_fee_per_gas[h], blocks.gas_used[h], blocks.gas_limit[h]
    )
    assert row["log_child_base_gwei"] == pytest.approx(np.log(child / 1e9))
    np.testing.assert_array_equal(future_fullness(blocks, [h])[0], full.iloc[h + 1 : h + 5])

    changed = blocks.copy()
    changed.loc[(changed.index > h) | (changed.index < h - 19)] = -123
    np.testing.assert_array_equal(features(changed, [h]), data)
    np.testing.assert_array_equal(features(blocks, [h + 2, h, h + 1])[1:2], data)


def test_targets_separate_from_predictors():
    blocks = _blocks()
    input_before = features(blocks, [19])
    target_before = future_fullness(blocks, [19])
    blocks.loc[20:23, "gas_used"] = 0
    np.testing.assert_array_equal(features(blocks, [19]), input_before)
    assert np.count_nonzero(target_before != future_fullness(blocks, [19])) == 4
    with pytest.raises(ValueError, match="estremi"):
        features(blocks, [18])
    with pytest.raises(ValueError, match="estremi"):
        future_fullness(blocks, [len(blocks) - 4])
    assert np.all(np.isfinite(features(blocks, [len(blocks) - 1])))
    blocks.loc[18, "block_number"] = 77
    with pytest.raises(ValueError, match="consecutivi"):
        features(blocks, [19])
