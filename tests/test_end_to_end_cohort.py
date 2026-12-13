import pandas as pd
import pytest

from experiments.math_exp.control_exp.end_to_end.cohort import VALIDATION_HEIGHT, eligible_origins


def test_five_observable_decisions_post_fit_and_five_same_day_outcomes():
    start = VALIDATION_HEIGHT - 2
    frame = pd.DataFrame(
        {
            "parent_height": range(start, start + 14),
            "paper_iloc": range(14),
            "warmup_complete": True,
            "day": ["2026-07-19"] * 11 + ["2026-07-20"] * 3,
            "split": ["validation"] * 11 + ["test"] * 3,
        }
    )
    # The last header can be a scored outcome without a fresh snapshot.
    frame.loc[10, "warmup_complete"] = False
    assert eligible_origins(frame).paper_iloc.tolist() == [2, 3, 4, 5]
    frame.loc[3, "warmup_complete"] = False
    assert eligible_origins(frame).paper_iloc.tolist() == [4, 5]
    assert eligible_origins(frame.drop(7)).empty
    with pytest.raises(ValueError):
        eligible_origins(pd.concat([frame.iloc[:3], frame]))
