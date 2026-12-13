import pandas as pd
import pytest

from experiments.math_exp.control_exp.execution_audit.economics import (
    LAWS,
    _check_versions,
    _metrics,
    _race_causes,
)


def test_mix_uses_inclusion_mass_before_dividing():
    def account(inclusion, price, blocks):
        return pd.DataFrame(
            [
                dict(
                    inclusion=inclusion,
                    paid=inclusion * price,
                    mass_steps=inclusion * blocks,
                    mass_seconds=0.0,
                    wait=0.0,
                    penalty=0.0,
                    objective=inclusion * price,
                )
            ]
        )

    result = _metrics(0.5 * account(0.2, 1, 3) + 0.5 * account(0.8, 2, 1)).iloc[0]
    assert result.cost_per_included == pytest.approx(1.8)
    assert result.blocks_per_included == pytest.approx(1.4)


def two_versions():
    # One origin, one raise. The old version can win in slot 2 with probability 0.25.
    fixed = dict(day="D", cutoff_ms=0, paid=1.5, inclusion=0.75, penalty=1, objective=2.5)
    for j in range(1, 6):
        fixed[f"q_{j}"] = 1 if j == 1 else 2
        fixed[f"p_{j}"] = 0.75 if j == 2 else 0
    arms = {}
    for scenario, (old, new) in zip(
        LAWS, [(0, 0.75), (0.25, 0.5), (0.25, 0), (0.25, 0), (0, 0)], strict=True
    ):
        row = dict(fixed)
        for j in range(1, 6):
            row[f"reach_{j}"] = 1 if j <= 2 else 1 - old - new
            row[f"empirical_{j}"] = False
            for v in range(1, j + 1):
                row[f"inc_slot{j}_version{v}"] = (old, new)[v - 1] if j == 2 else 0
        arms[scenario] = pd.DataFrame([row])
    return arms, pd.DataFrame([fixed])


def test_old_version_cannot_take_new_probability_even_with_same_total():
    arms, original = two_versions()
    _check_versions(arms, original)
    arms["race"][["inc_slot2_version1", "inc_slot2_version2"]] = [0.75, 0]
    with pytest.raises(AssertionError):
        _check_versions(arms, original)


def test_delay_forbids_immediate_raised_version():
    arms, original = two_versions()
    arms["delay_1"][["inc_slot2_version1", "inc_slot2_version2"]] = [0, 0.25]
    with pytest.raises(ValueError, match="delay_1"):
        _check_versions(arms, original)


def test_hold_keeps_previous_publication_and_older_stays_separate():
    arms, _ = two_versions()
    frame = arms["race"]
    frame[["q_4", "q_5"]] = [5, 5]
    frame[["inc_slot4_version1", "inc_slot4_version2", "inc_slot4_version4"]] = [0.01, 0.02, 0.03]
    causes = _race_causes(frame)
    assert causes.loc[3, "reached_mass"] == 0
    assert causes.loc[4].tolist() == pytest.approx([0.25, 0.02, 0.03, 0.01, 0.19, 0.0])
