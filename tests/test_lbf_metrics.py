import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.laurent_benchmark import metrics


def test_bracket_per_family_and_sigma_does_not_extrapolate_or_select_on_cost():
    data = []
    for key, rate in zip(
        [*metrics.LBF, *metrics.CAL], [0.80, 0.90, 0.95, 0.99, 0.70, 0.90, 0.90, 0.96], strict=True
    ):
        data.append((key, 4, rate))
    for model in metrics.MAIN:
        data.extend((model, sigma, target) for sigma, target in [(3, 0.90), (4, 0.925), (5, 1.0)])
    x = pd.DataFrame(data, columns=["policy", "sigma", "inc_1"]).assign(
        scenario="check", origin=10, inc_2=0.0, inc_3=0.0, inc_4=0.0, inc_5=0.0
    )
    a = metrics.select(x)
    rows = {(r["family"], r["sigma"]): r for r in a if r["model"] == "bellman_ar"}
    assert rows["raw", 5]["left"] is None
    assert rows["cal", 5]["nearest"] == "laurent_cal_99"
    assert rows["cal", 3]["left"] == rows["cal", 3]["right"] == "laurent_cal_90"
    assert rows["raw", 4]["right_weight"] == pytest.approx(0.5)
    assert rows["cal", 4]["right_weight"] == pytest.approx(0.025 / 0.06)


def test_pooled_payment_cluster_size_and_mixture_contrasts():
    rows = []
    # Two origins on day 1 and one on day 2. Differential means must weight n=2 and n=1.
    for key in ["laurent_80", "laurent_90", "bellman_ar_m4"]:
        for i, t in enumerate([10, 11, 86_400_010]):
            p = {"laurent_80": 0.1, "laurent_90": 0.5, "bellman_ar_m4": 0.2}[key]
            paid = (i + 1) * (2 if key == "bellman_ar_m4" else 1)
            rows.append(
                dict(
                    key=key,
                    cutoff_ms=t,
                    inclusion=p,
                    paid=paid,
                    objective=paid,
                    base_paid=paid,
                    priority_paid=0,
                    pending=1 - p,
                    no_submit=0,
                )
            )
    rule = dict(
        family="raw",
        model="bellman_ar",
        sigma=4,
        left="laurent_80",
        right="laurent_90",
        right_weight=0.25,
    )
    bands = metrics.paired_bootstrap(pd.DataFrame(rows), [rule], "day")
    mixture = bands[bands.reference == "mixture_raw_for_bellman_ar_m4"].set_index("metric")
    assert mixture.loc["inclusion", "estimate"] == pytest.approx(0, abs=1e-14)
    assert mixture.loc["paid", ["estimate", "lower", "upper"]].astype(float).tolist() == [2, 1.5, 3]
    assert mixture.loc["paid_if_included", "estimate"] == pytest.approx(10)
    none = metrics.estimands(np.zeros(len(metrics.COSTS)))
    assert np.isnan(none[-1])
