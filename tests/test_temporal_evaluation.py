import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.temporal_bellman.evaluation import (
    FEE_COLUMNS,
    REFERENCE_LEVELS,
    score_matched,
)
from experiments.math_exp.control_exp.temporal_bellman.prospective import (
    FAMILY,
    START,
    family_intervals,
)


def test_matched_scores_conditioned_signs_and_regime_reconstruction():
    fees = np.array([[10, 5, 5, 8, 8], [11, 17, 7, 9, 8], [12, 12, 12, 12, 12]])
    frame = pd.DataFrame(fees, columns=FEE_COLUMNS)
    frame["timestamp_utc_s"] = np.arange(3) * 86400
    frame["temporal"] = [2, 2, 5]
    for key in REFERENCE_LEVELS:
        frame[key] = [1, 1, 1]
    result = score_matched(
        frame, [0.2, 1, 1.8], price_cuts=[10, 11, 11.5], fullness_cuts=[0.6, 1.2], resamples=99
    )
    assert result["scores"].set_index("law").loc["temporal", "accuracy_pct"] == pytest.approx(
        100 / 3
    )
    regimes = result["regimes"].query("reference == 'kairos'")
    for _, groups in regimes.groupby("grouping"):
        assert groups.n.sum() == 3
        assert groups.contribution_wei.sum() == pytest.approx(1 / 3)
    weekly = regimes.query("grouping == 'week'").iloc[0]
    assert weekly.mean_unfavorable_delta_wei == 6
    assert weekly.mean_favorable_delta_wei == -5
    assert weekly.lower_3d_wei == weekly.upper_3d_wei == pytest.approx(1 / 3)
    assert weekly.equal_n == 1
    frame.loc[0, "temporal"] = 6
    with pytest.raises(ValueError, match="offset"):
        score_matched(frame, [0.2, 1, 1.8], price_cuts=[10, 11, 11.5], fullness_cuts=[0.6, 1.2])


def test_confirmation_five_paired_policies_adjusted_and_dated():
    times = int(START.timestamp()) + 86400 * np.arange(45)
    fees = np.tile([7, 4, 10, 5, 3], (45, 1))
    decisions = {key: np.full(45, 2) for key in FAMILY}
    decisions["kairos"] = np.ones(45, dtype=int)
    decisions["refined64"] = np.ones(45, dtype=int)
    result = family_intervals(fees, times, decisions)
    assert len(result) == 10
    assert (result.family_size == 5).all()
    primary = result.query("primary").set_index("candidate")
    assert primary.loc["temporal", "upper_simultaneous"] == -3
    assert primary.loc["temporal", "superior_primary"]
    assert not primary.loc["refined64", "superior_primary"]
    assert (primary.individual_adjusted_confidence == 0.99).all()
    with pytest.raises(AssertionError):
        family_intervals(fees, times - 86400, decisions)
    with pytest.raises(ValueError, match="five"):
        family_intervals(fees, times, {k: v for k, v in decisions.items() if k != "continuation"})


def test_long_history_predecessor_and_half_open_confirmation_dates():
    from experiments.math_exp.control_exp.temporal_bellman.prospective import END, eligible_rows

    end, start = int(END.timestamp()), int(START.timestamp())
    times = np.r_[
        np.arange(start - 100, start),
        start + 86400 * np.arange(45),
        end - 1,
        np.arange(end, end + 5),
    ]
    headers = pd.DataFrame(dict(timestamp=times, block_number=np.arange(len(times))))
    for lag in (20, 50, 100):
        subset = headers.iloc[100 - lag :].reset_index(drop=True)
        rows = eligible_rows(subset, lag)
        assert rows[0] == lag
        assert subset.timestamp.iloc[rows[0]] == start
        assert subset.timestamp.iloc[rows[-1]] == end - 1
        assert subset.timestamp.iloc[rows[-1] + 1] == end
        with pytest.raises(ValueError):
            eligible_rows(subset.iloc[1:].reset_index(drop=True), lag)
    gap = headers.copy()
    gap.loc[10, "block_number"] = gap.loc[9, "block_number"]
    with pytest.raises(ValueError, match="history"):
        eligible_rows(gap, 100)


def test_foreign_freeze_rejected_before_historical_access(tmp_path):
    from experiments.math_exp.control_exp.temporal_bellman.evaluation import score_historical

    impostor = tmp_path / "freeze.json"
    impostor.write_text('{"winner": "simulated"}')
    with pytest.raises(ValueError, match="freeze"):
        score_historical([], [], [], [], [], price_cuts=[], fullness_cuts=[], freeze=impostor)
