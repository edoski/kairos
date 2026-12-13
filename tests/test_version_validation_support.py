import pandas as pd

from experiments.math_exp.control_exp.version_validation.support import covariates, fit_cells


def test_cell_requires_distinct_known_nonces_parents_and_days():
    f = pd.DataFrame(
        {
            "group": [f"nonce-{i}" for i in range(20)],
            "exact": 4,
            "day": ["06"] * 19 + ["07"],
            "parent_height": range(20),
            "outcome": "new",
            "proof_until_day": ["06"] * 19 + ["08"],
        }
    )
    copies = pd.concat([f] * 3, ignore_index=True)
    early = fit_cells(copies, "exact", "07").loc[4]
    assert (early.n, early.known, early.supported) == (20, 19, False)
    late = fit_cells(copies, "exact", "08").loc[4]
    assert (late.n, late.known, late.supported) == (20, 20, True)


def test_price_and_bump_granularity():
    f = pd.DataFrame(
        {
            "parent_height": [9, 9, 9],
            "age_ms": [0, 12000, 12000],
            "prev_q_wei": [-1, 0, 100],
            "q_wei": [100, 100, 250],
            "action": ["fresh", "raise", "raise"],
        }
    )
    blocks = pd.DataFrame({"base_wei": [8], "x": [1.2]}, index=[9])
    out = covariates(f, blocks, 9)
    assert out.delta_wei.tolist() == [0, 100, 150]
    assert out.pct_band.tolist() == [0, 7, 5]
    assert out.age_band.tolist() == [0, 1, 1]
    assert out.prev_band.nunique() == 3
