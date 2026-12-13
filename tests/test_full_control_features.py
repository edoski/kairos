"""Lineage of frozen signals and use of the initial price band at renewed decisions."""

import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.full_control import features as impl


def test_band_is_fixed_at_origin_for_all_five_renewals():
    def partition(cut):
        return dict(
            partition={
                "kind": "quantile",
                "cuts1": np.array([cut]),
                "cuts2": [np.array([1.0])] * 2,
                "mapping": np.arange(4),
                "n2": 2,
                "n3": 1,
            }
        )

    kernels = [partition(0.5), partition(1.5)]
    # Same closed parent on overlapping paths, different price bands at their origins.
    signals = np.column_stack((np.ones(6), np.arange(6) % 2 + 0.5))
    positions = np.arange(5) + np.array([[0], [1]])
    result = impl._states(
        {"activity": signals}, positions, np.array([0, 1]), {"activity": {"kernels": kernels}}
    )
    np.testing.assert_array_equal(result["activity"], [[2, 3, 2, 3, 2], [1, 0, 1, 0, 1]])


def test_same_features_and_weights_under_altered_future_after_each_wait():
    n = 48
    rng = np.random.default_rng(20261212)
    tape = pd.DataFrame(
        dict(
            block_number=25_000_000 + np.arange(n),
            timestamp=1_780_000_000 + 12 * np.arange(n),
            base_fee_per_gas=rng.integers(30_000_000, 50_000_000, size=n),
            gas_limit=np.full(n, 60_000_000),
            gas_used=rng.integers(10_000_000, 50_000_000, size=n),
            tx_count=rng.integers(50, 200, size=n),
            effective_priority_fee_per_gas_p50=np.full(n, 1_000),
            effective_priority_fee_per_gas_p90=np.full(n, 10_000),
        )
    )
    for j in range(1, n):
        tape.at[j, "base_fee_per_gas"] = impl.immediate(tape, np.array([j - 1])).item()
    models = impl.load_models()
    fit = impl.encoder_fit()
    original = impl._signals_at(tape, 19, n - 1, fit)
    design = impl.design(tape, 19, n - 1)
    for step in range(5):
        cut = 22 + step
        changed = tape.copy()
        changed.loc[cut + 1 :, "gas_used"] = 60_000_000
        changed.loc[cut + 1 :, "tx_count"] = 2_000
        changed.loc[cut + 1 :, "effective_priority_fee_per_gas_p50"] = 999_000
        changed.loc[cut + 1 :, "effective_priority_fee_per_gas_p90"] = 1_000_000
        # The target base fee of the next slot is fixed by the last unmodified header.
        for j in range(cut + 1, n):
            changed.at[j, "base_fee_per_gas"] = impl.immediate(changed, np.array([j - 1])).item()
        alternative = impl._signals_at(changed, 19, n - 1, fit)
        for before, after in zip(design, impl.design(changed, 19, n - 1), strict=True):
            np.testing.assert_array_equal(before[: cut + 1], after[: cut + 1])
        for arm in models:
            np.testing.assert_array_equal(original[arm][: cut - 18], alternative[arm][: cut - 18])
            assert not np.array_equal(original[arm][cut - 18], alternative[arm][cut - 18])
