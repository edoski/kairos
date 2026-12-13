import numpy as np
import pytest

from experiments.math_exp.control_exp.paper_timing_metrics import (
    paired_intervals,
    rolling_offsets,
    timing_metrics,
)
from kairos.observations import classification_metrics, economic_metrics


def test_timing_matches_native_metrics_including_earliest_tie_and_negative_saving():
    fees = np.array([[10, 4, 4, 8, 12], [20, 22, 23, 24, 25], [5, 7, 4, 3, 8]], dtype=np.uint64)
    offsets = np.array([3, 5, 4], dtype=np.uint64)
    result = timing_metrics(fees, offsets)
    native = classification_metrics(offsets.astype(np.int64) - 1, np.array([1, 0, 3]))
    assert result["accuracy_pct"] == pytest.approx(100 / 3)
    assert result["macro_f1_pct"] == pytest.approx(100 * native["f1_macro"])
    # The native helper also accepts a historical P50 for another metric.
    native_fees = economic_metrics(
        {
            "immediate_base_fee_per_gas": fees[:, 0].astype(float),
            "minimum_base_fee_per_gas": np.array([4, 20, 3]),
            "selected_base_fee_per_gas": np.array([4, 25, 3]),
            "immediate_effective_priority_fee_per_gas_p50": np.ones(3),
            "selected_effective_priority_fee_per_gas_p50": np.zeros(3),
        },
        "selected",
    )
    assert result["savings_pct"] == pytest.approx(100 * native_fees["base_fee_savings"])
    assert result["over_optimum_pct"] == pytest.approx(100 * native_fees["base_fee_optimality_gap"])


def test_paired_bootstrap_matches_direct_resampling_of_whole_clusters():
    fees = np.array([[9, 8, 7, 6, 5], [8, 7, 6, 5, 8], [5, 6, 7, 8, 9], [9, 5, 6, 7, 8]])
    ours, theirs = np.array([5, 2, 1, 2]), np.array([5, 4, 1, 5])
    days = np.array([0, 0, 0, 1])
    summary = paired_intervals(fees, ours, theirs, days, resamples=24, seed=8).set_index("metric")
    metrics = list(summary.index)

    def difference(rows):
        candidate = timing_metrics(fees[rows], ours[rows])
        reference = timing_metrics(fees[rows], theirs[rows])
        return [candidate[m] - reference[m] for m in metrics]

    direct = []
    draws = np.random.default_rng(8).multinomial(2, [0.5, 0.5], size=24)
    for w in draws:
        direct.append(difference(np.repeat(np.arange(len(days)), w[days])))
    np.testing.assert_allclose(summary.delta, difference(np.arange(len(fees))), atol=1e-12)
    np.testing.assert_allclose(
        summary[["lower", "upper"]], np.quantile(direct, [0.025, 0.975], 0).T
    )
    same = paired_intervals(fees, ours, ours, days, resamples=24)
    np.testing.assert_array_equal(same[["delta", "lower", "upper"]], 0)


def test_rolling_advances_only_on_terminal_prediction_and_reads_updated_head():
    actions = {
        5: np.array([4, 5, 1, 1, 1]),
        4: np.array([2, 1, 4, 1, 1]),
        3: np.array([1, 1, 2, 3, 1]),
        2: np.array([2, 1, 1, 1, 2]),
    }
    np.testing.assert_array_equal(rolling_offsets(actions, [0, 1]), [2, 5])
    with pytest.raises(ValueError, match="missing"):
        rolling_offsets({**actions, 2: actions[2][:3]}, [1])
    with pytest.raises(ValueError, match="offset"):
        rolling_offsets({**actions, 5: np.array([0, 4])}, [0])


def test_metrics_reject_missing_or_invalid_economic_denominators_and_origins():
    with pytest.raises(ValueError, match="positive"):
        timing_metrics([[0, 1, 2, 3, 4]], [5])
    with pytest.raises(ValueError, match="integer offset"):
        timing_metrics([[1, 2, 3, 4, 5]], [1.7])
    with pytest.raises(ValueError, match="two clusters"):
        paired_intervals([[1, 2, 3, 4, 5]], [1], [5], [42])
