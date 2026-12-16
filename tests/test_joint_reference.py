import pandas as pd
import pytest

from experiments.math_exp.control_exp.joint_economic.reference import compare, fixture


def test_joint_two_slot_reference():
    result = fixture()
    assert result["send_zero"] < result["send_one"] < result["wait"]
    # Incorrect product of marginal survival and continuation for a zero bid.
    assert abs(result["send_zero"] - (16 / 4 + 0.75 * result["wait"])) > 0.2
    assert result["bids"][-1] == [-1] * 5


def test_reference_rejects_misaligned_aggregate():
    with pytest.raises(AssertionError):
        compare(dict(cost=1.0, mass=2.0), pd.Series(dict(mass=1.0, cost=2.0)))
