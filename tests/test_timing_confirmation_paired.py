import numpy as np
import pytest

from experiments.math_exp.control_exp.timing_confirmation.paired import paired

TS = np.datetime64("2027-01-01T00:00:00").astype("i8") + 86400 * np.arange(45)


def test_origin_weights_and_circular_intervals():
    ts = np.r_[TS, TS[-1] + 12]
    delta = np.r_[np.arange(-22, 23), -68]
    result = paired(ts, delta)
    assert result["delta_wei"] == -68 / 46
    assert result["daily"][-1] == {"date_utc": "2027-02-14", "n": 2, "sum_delta_wei": -46}
    for span in (3, 7):
        start = np.random.default_rng(2026).integers(45, size=(5000, (44 + span) // span))
        ids = (start[:, :, None] + np.arange(span)).reshape(5000, -1)[:, :45] % 45
        repeats = (ids == 44).sum(axis=1)
        samples = (delta[ids].sum(axis=1) - 68 * repeats) / (45 + repeats)
        np.testing.assert_array_equal(
            result["ci95_wei_by_span_days"][str(span)], np.quantile(samples, [0.025, 0.975])
        )


@pytest.mark.parametrize("value, verdict", [(-1, "lower_cost"), (1, "higher_cost")])
def test_strict_sign_and_touching_zero(value, verdict):
    result = paired(TS, np.full(45, value))
    assert result["verdict"] == verdict
    assert result["ci95_wei_by_span_days"]["1"] == [value, value]
    assert paired(TS, value * (TS == TS[0]))["verdict"] == "inconclusive"


def test_sensitivity_checks_cannot_overrule_three_days():
    result = paired(TS, np.tile([-3, -3, 5], 15))
    ci = result["ci95_wei_by_span_days"]
    assert ci["1"][0] < 0 < ci["1"][1]
    assert ci["3"] == [-1 / 3, -1 / 3]
    assert result["verdict"] == "lower_cost"


def test_reject_incomplete_or_unpaired_days():
    for ts in (TS[1:], TS + 86400, np.r_[TS, TS[-1]], TS[::-1]):
        with pytest.raises(ValueError):
            paired(ts, np.zeros_like(ts))
    with pytest.raises(ValueError):
        paired(TS, np.zeros(45))
    with pytest.raises(ValueError):
        paired(TS, TS[1:])
