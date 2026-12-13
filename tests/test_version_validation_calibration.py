import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.version_validation.calibration import forecast


class FixedHazards:
    def _predict(self, origin, step, effective_tip, age, fresh, rival):
        assert (origin, step, age, fresh, rival) == (10, 2, 0, True, False)
        np.testing.assert_array_equal(effective_tip, [2, 4])
        return np.array([0.3, 0.6]), None


def test_forecast_uses_only_visible_versions_and_parent_fee():
    blocks = pd.DataFrame(
        {"cutoff_ms": [1000, 13000, 25000], "next_base_wei": [8, 8, 9]}, index=[10, 11, 12]
    )
    versions = pd.DataFrame(
        {
            "group": ["g"] * 3,
            "tx_hash": ["old", "new", "future"],
            "observed_ms": [1500, 12000, 13700],
            "q_wei": [2, 5, 6],
            "fee_cap": [14, 12, 14],
            "tx_type": [2] * 3,
            "gas": [21000] * 3,
            "data_size": [0] * 3,
            "to": ["A"] * 3,
            "value": [1] * 3,
        }
    )
    risk = pd.DataFrame(
        [
            dict(
                group="g",
                parent_height=11,
                origin_height=10,
                visible_versions=2,
                cutoff_ms=13000,
                prev_hash="old",
                tx_hash="new",
                day="2026-07-20",
                age_ms=11500,
                action="raise",
                wide_cap=False,
                outcome1="other",
                outcome1_strict="unknown",
            )
        ]
    )
    pred = forecast(risk, versions, blocks, FixedHazards()).set_index("scenario")
    np.testing.assert_allclose(
        pred.loc["race", ["p_old", "p_new", "p_none"]].astype(float), [0.3, 0.3, 0.4]
    )
    np.testing.assert_allclose(pred.loc["delay_1", ["p_old", "p_new"]].astype(float), [0.3, 0.0])
    pd.testing.assert_frame_equal(
        pred, forecast(risk, versions.iloc[:2], blocks, FixedHazards()).set_index("scenario")
    )
