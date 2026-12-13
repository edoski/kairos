import numpy as np
import pytest

from experiments.math_exp.control_exp.temporal_bellman.development import paired_costs


def test_paired_dev_cost_and_contributions_weight_origins():
    fees = np.full((6, 5), 10)
    fees[:, 1] = [8, 8, 8, 10, 11, 11]
    # Three, one and two observations on successive UTC days.
    when = np.array([0, 1, 2, 86400, 172800, 172801])
    result = paired_costs(
        fees,
        when,
        [2] * 6,
        [1] * 6,
        price_cuts=[7, 9, 15],
        fullness=np.ones(6),
        fullness_cuts=[0.6, 1.4],
        candidate="gru",
        reference="mlp",
        resamples=99,
    )
    p = result["paired"]
    assert set(p.reference) == {"mlp"} and set(p.span_days) == {1, 3}
    assert p.favorable_n.tolist() == [3, 3]
    assert p.unfavorable_n.tolist() == [2, 2]
    assert p.different_offset_n.tolist() == [6, 6]
    np.testing.assert_allclose(p.delta_wei, -4 / 6)
    np.testing.assert_allclose(
        p.favorable_contribution_wei + p.unfavorable_contribution_wei, p.delta_wei
    )
    np.testing.assert_allclose(result["paired_daily"].delta_wei, [-2, 0, 1])
    # At exactly three days a circular three-day block contains every origin.
    np.testing.assert_allclose(p.query("span_days==3")[["lower_wei", "upper_wei"]], -4 / 6)
    assert (
        p.fewer_cost_days.tolist() == p.higher_cost_days.tolist() == p.equal_days.tolist() == [1, 1]
    )
    with pytest.raises(ValueError, match="one-based"):
        paired_costs(
            fees,
            when,
            [0] * 6,
            [1] * 6,
            price_cuts=[7, 9, 15],
            fullness=np.ones(6),
            fullness_cuts=[0.6, 1.4],
            candidate="gru",
            reference="mlp",
        )
