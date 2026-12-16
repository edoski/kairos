"""Small synthetic landmarks, independent of the historical corpus."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from experiments.math_exp.control_exp.transition_training import inclusion as i

CURVE = dict(features=["log_q"], center=[0], scale=[1], beta=[-0.7, 0.4])


def test_root_offset_leaves_wait_and_unobserved_continuation_unchanged():
    blocks = pd.DataFrame(dict(x=np.arange(5) / 3, next_base_wei=np.arange(5) + 10))
    fees, tips = blocks.next_base_wei.to_numpy()[None], np.array([0, 3])
    cont = (50 - np.arange(10)).reshape(1, 5, 2)
    p = i.bellman.inclusion(tips, 0, 0, 0, CURVE)
    cost = fees[..., None] + tips
    scores = np.concatenate((fees[..., None], p * cost + (1 - p) * cont), axis=2)
    params = dict(center=[0, 0], scale=[1, 1], state=[0, 0, 0])
    args = scores, fees, tips, blocks, np.array([0]), CURVE
    np.testing.assert_array_equal(i.adjust(*args, params), scores)
    params["state"] = [0.2, 0.5, 0]
    result = i.adjust(*args, params)
    alt = expit(-0.7 + 0.4 * np.log1p(tips) + 0.2 + 0.5 * blocks.x.to_numpy()[:, None])
    np.testing.assert_array_equal(result[..., 0], scores[..., 0])
    np.testing.assert_allclose(result[..., 1:], alt * cost + (1 - alt) * cont)


def test_factual_fit_uses_only_training_statistics_and_disjoint_validation_groups(
    tmp_path, monkeypatch
):
    path = tmp_path / "synthetic.parquet"
    monkeypatch.setattr(i, "LANDMARKS", path)
    monkeypatch.setattr(i.bellman, "parameters", lambda _: (10, [0, 3]))
    origins = np.arange(24)
    blocks = pd.DataFrame(dict(x=origins % 2, next_base_wei=origins + 10))
    labels = pd.DataFrame(
        dict(
            parent_height=origins,
            day=origins // 8,
            group=origins,
            common_economic_origin=True,
            wide_cap=True,
            population=np.where(origins % 4 < 2, "fresh", "pending"),
            q_wei=3,
            y=origins % 2,
        )
    )
    labels.loc[8, "group"] = 0
    labels.loc[9, "wide_cap"] = False
    labels.loc[10, "q_wei"] = 11
    labels.loc[11, "y"] = np.nan
    labels.to_parquet(path, index=False)
    train, valid, test = np.split(origins, 3)
    params = i.fit(tmp_path, blocks, train, valid, CURVE)
    assert params == json.loads((tmp_path / "inclusion_fit.json").read_text())
    assert params["removed_validation_rows"] == 1
    assert params["state"][1] > 0
    assert not params["stable"]  # no admissible factual observation in validation half 1
    np.testing.assert_allclose(params["center"], [0.5, np.log(train + 10).mean()])
    assert not (tmp_path / "inclusion_test.csv").exists()
    with pytest.raises(ValueError, match="later test"):
        i.diagnose(tmp_path, blocks, train, CURVE, params, "test")
    table = i.diagnose(tmp_path, blocks, test, CURVE, params, "test")
    assert set(table.population) == {"all", "fresh", "pending"}
    assert table.n.max() == len(test)
