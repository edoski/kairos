import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.full_control import analysis


def test_freeze_prefers_primary_exact_and_does_not_extrapolate():
    members = ["a", "b", "c"]
    rates = {"a": 0.9, "b": 0.9, "c": 1.0}
    assert analysis.match(rates, 0.9, members)["left"] == "a"
    match = analysis.match(rates, 0.95, members)
    assert match["method"] == "bracket"
    np.testing.assert_allclose(match["weight"], 0.5)
    assert analysis.match(rates, 0.8995, members)["method"] == "tolerance"
    assert analysis.match(rates, 0.898, members)["method"] == "outside"


def test_conditional_bootstrap_reweights_both_denominators():
    # Two UTC blocks. All-first/all-second draws give the two single-block extremes.
    left = pd.DataFrame(
        dict(
            paid=[2.0, 4.0],
            inclusion=[0.1, 1.0],
            mass_steps=[0.1, 1.0],
            objective=[3.0, 4.0],
            cutoff_ms=[0, 10800000],
            day=["a", "b"],
        )
    )
    right = left.copy()
    right["paid"] = [1.0, 2.0]
    right["inclusion"] = [0.2, 0.5]
    records, daily = [], []
    analysis.paired(left, right, dict(kind="direct"), records, daily)
    (row,) = [r for r in records if r["metric"] == "paid_if_included"]
    np.testing.assert_allclose(row["delta"], 6 / 1.1 - 3 / 0.7)
    np.testing.assert_allclose([row["lower"], row["upper"]], [0.0, 15.0])
