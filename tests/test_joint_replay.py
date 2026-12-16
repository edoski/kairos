"""Cross-check the compressed training lookup and repricing against frozen July code."""

import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.end_to_end import bellman
from experiments.math_exp.control_exp.joint_economic import replay
from experiments.math_exp.control_exp.version_validation import replay as versions


@pytest.fixture(scope="module")
def sample():
    episodes = pd.read_parquet(replay.historical.OLD / "cohort/episodes.parquet")
    origins = episodes.loc[episodes.split == "train", "parent_height"].to_numpy()[::251]
    return replay.Evaluator(origins)


def test_same_conditional_law_for_every_submit_age_and_tip(sample):
    _, tips = bellman.parameters(4)
    h = sample.hazards(tips)
    assert h.dtype == np.float32
    assert h.shape == (len(sample.origins), 5, 5, len(tips))
    np.testing.assert_array_equal(sample.hazards(tips, [3, 0]), h[[3, 0]])
    for start in range(5):
        for i, tip in enumerate(tips):
            plan = np.full((len(sample.origins), 5), tip)
            plan[:, :start] = -1
            expected, _ = sample.env.hazards(sample.origins, plan)
            np.testing.assert_array_equal(h[:, :, start, i], expected.astype(np.float32))


@pytest.mark.parametrize("delay", [False, True])
def test_charge_only_winning_version_and_count_decisions(sample, delay):
    m, tips = bellman.parameters(4)
    plan = np.resize(
        [[-1] * 5, [-1, -1, -1, 0, tips[8]], [0, tips[1], tips[9], tips[9], tips[13]]],
        (len(sample.origins), 5),
    )
    frame = sample.score(plan, m, "cases", delay=delay)
    np.testing.assert_array_equal(frame[versions.Q], plan)
    assert frame.no_submit.iloc[0] == 1
    assert frame.objective.iloc[0] == m / 1e9
    assert frame.paid.iloc[0] == 0
    assert frame.visible_5.iloc[1] == (0 if delay else tips[8])
    assert frame.replacement_mass.iloc[1] == 1 - frame.p_4.iloc[1]
    assert (frame.unsupported_attempt_mass >= frame.post_raise_attempt_mass).all()
    # Independent vintage assignment (one version per publication slot).
    born, steps, single = versions.hazard_inputs(frame, sample.env)
    hazard = versions.competing(born, steps, single, "delay_1" if delay else "instant")
    expected, reach, _ = versions.account(frame.assign(M_wei=m), hazard, born, np.zeros_like(plan))
    cols = ["mass_steps", "paid", "inclusion", "priority_paid", "penalty", "objective"]
    np.testing.assert_allclose(frame[cols], expected[cols], atol=1e-14, rtol=0)
    np.testing.assert_allclose(frame.blocks_to_inclusion_or_deadline, reach.sum(axis=1))


def test_delay_does_not_hide_withdrawals_or_bids_above_cap(sample):
    for bids in [[-1, 0, -1, 0, 0], [1, 2, 2, 2, 1], [1, 2, 2, 2, 4]]:
        with pytest.raises(ValueError, match="bid path"):
            sample.score(np.tile(bids, (len(sample.origins), 1)), 3, "bad", delay=True)
    with pytest.raises(ValueError, match="eligible"):
        replay.Evaluator(sample.origins[::-1])
