import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.version_validation import replay
from experiments.math_exp.control_exp.version_validation.scenario_metrics import FIELDS, tipping


def test_vintage_race_three_competing_offers_and_old_first_hit():
    born = np.array([[0, 1, 2, -1, -1]])
    steps = np.arange(5)[None, :]
    p = np.broadcast_to(np.array([0.2, 0.5, 0.8, 1.0, 1.0]), (1, 5, 5))
    race = replay.competing(born, steps, p, "race")
    np.testing.assert_allclose(race[0, 2], [0.2, 0.3, 0.3, 0, 0])
    np.testing.assert_allclose(race.sum(axis=2), [[0.2, 0.5, 0.8, 0.8, 0.8]])
    first = replay.competing(born, steps, p, "first_only")
    np.testing.assert_allclose(first[0, 4], [0.2, 0, 0, 0, 0])
    delay = replay.competing(born, steps, p, "delay_1")
    np.testing.assert_allclose(delay[0, 2], [0, 0.5, 0, 0, 0])
    instant = replay.competing(born, steps, p, "instant")
    np.testing.assert_allclose(instant[0, 2], [0, 0, 0.8, 0, 0])
    interrupted = replay.competing(born, steps, p, "interrupted")
    assert not interrupted[0, 1:].any()


def test_single_payment_units_absorption_and_terminal():
    born = np.array([[0, 1, -1, -1, -1]])
    steps = np.arange(5)[None, :]
    p = np.zeros((1, 5, 5))
    p[:, 1, 0] = 0.25
    p[:, 1, 1] = 0.75
    p[:, 2:, 0] = 0.5
    p[:, 2:, 1] = 0.8
    hazard = replay.competing(born, steps, p, "race")
    plan = np.array([2, 8, 8, 8, 8])
    fields = dict(origin=[100], day=["D"], cutoff_ms=[2000], policy=["unit"], M_wei=[9000])
    fields.update({key: [val] for key, val in zip(replay.Q, plan, strict=True)})
    fields.update({key: [10] for key in replay.BASE})
    part = pd.DataFrame(fields)
    out, reach, vintages = replay.account(part, hazard, born, steps)
    np.testing.assert_allclose(vintages[0, 1, :], [0.25, 0.5, 0, 0, 0])
    assert out.terminal_mass.iloc[0] == pytest.approx(0.25 * 0.2**3)
    assert out.inclusion.iloc[0] + out.terminal_mass.iloc[0] == pytest.approx(1)
    assert out.paid.iloc[0] * 1e9 == pytest.approx(
        (vintages[0, :, 0].sum() * 12) + (vintages[0, :, 1].sum() * 18)
    )
    assert out.penalty.iloc[0] * 1e9 == pytest.approx(out.terminal_mass.iloc[0] * 9000)
    assert np.all(np.diff(reach[0]) <= 0)
    p[:] = 0
    empty, _, _ = replay.account(part, p, born, steps)
    assert empty.paid.iloc[0] == 0
    assert empty.terminal_mass.iloc[0] == 1
    assert empty.objective.iloc[0] == pytest.approx(9000 / 1e9)


def test_tipping_recomputes_conditional_denominators():
    def row(inc, paid):
        return dict(zip(FIELDS, [inc, paid, inc, 12 * inc, 1, 0, paid], strict=True))

    curves = dict(
        instant=dict(base=row(0.8, 0.2), ramp=row(0.8, 0.3)),
        delay=dict(base=row(0.4, 0.25), ramp=row(0.5, 0.2)),
    )
    roots, regions = tipping(curves)
    cost = roots.loc[roots.metric == "cost_per_included"].iloc[0].exposure
    assert 0 < cost < 1
    assert (0.2 + cost * 0.05) / (0.8 - cost * 0.4) == pytest.approx(
        (0.3 - cost * 0.1) / (0.8 - cost * 0.3)
    )
    assert regions.iloc[0].comparable
    assert not regions.iloc[-1].comparable


def test_empirical_supported_only_when_two_versions_priceable():
    born = np.array([[0, 1, -1, 3, -1], [-1, 1, -1, -1, -1]])
    actions = []
    for origin in [21, 22]:
        for j in range(1, 6):
            if origin == 22 and j == 1:
                continue
            actions.append(
                dict(
                    origin=origin,
                    policy="arm",
                    slot=j,
                    action="post_hold",
                    near_supported=True,
                    near_known=20,
                    near_old=3,
                    near_new=8,
                    near_none=9,
                    near_cancel=0,
                    near_other=0,
                )
            )
    aligned = replay.align_support(pd.DataFrame(actions), [21, 22], "arm", born)
    applied, rates = replay.empirical_rates(aligned, born)
    np.testing.assert_array_equal(applied[0], [False, True, True, False, False])
    assert not applied[1].any()
    np.testing.assert_allclose(rates[0, 2, :], [0.15, 0.4, 0, 0, 0])
    aligned.loc[(21, 3), "near_cancel"] = 1
    assert not replay.empirical_rates(aligned, born)[0][0, 2]
