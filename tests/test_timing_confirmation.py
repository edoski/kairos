"""Small synthetic boundary cases for the timing-only dry run."""

import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.timing_confirmation import freeze, replay, verify


def blocks():
    return pd.DataFrame(
        dict(
            block_number=[200, 201, 202],
            timestamp=[100, 112, 136],
            base_fee_per_gas=50,
            gas_used=100,
            gas_limit=201,
            tx_count=2,
            effective_priority_fee_per_gas_p50=0,
            effective_priority_fee_per_gas_p90=1,
        )
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("block_number", 200),
        ("block_number", 203),
        ("timestamp", 100),
        ("base_fee_per_gas", 51),
        ("gas_used", 202),
        ("tx_count", -1),
        ("effective_priority_fee_per_gas_p50", 2),
        ("effective_priority_fee_per_gas_p90", -1),
    ],
)
def test_block_checks(field, value):
    tape = blocks()
    assert replay.validate(tape).last_block == 202  # An empty slot is allowed.
    tape.loc[1, field] = value
    with pytest.raises(ValueError):
        replay.validate(tape)


def test_tied_minimum_and_forced_deadline():
    fees = np.array([[8, 4, 4, 5, 6], [8, 5, 3, 5, 4]])
    out = replay.outcomes(fees, {"a": np.array([3, 5], dtype="u1")})
    assert out.a_cost.tolist() == [4, 4]
    assert out.a_regret.tolist() == [0, 1]
    assert out.a_hit.tolist() == [False, False]
    assert replay.outcomes(fees, {"a": np.array([2, 3])}).a_hit.all()


def test_first_difference_and_tolerance():
    h = [200, 201, 202]
    a = np.array([1.0, 2.0, 3.0])
    verify.same("signals", h, a, a + 1e-7, 1e-6)
    with pytest.raises(ValueError, match="first parent 201"):
        verify.same("fee", h, a, a + [0, 1, 1])
    with pytest.raises(ValueError, match="first parent 200"):
        verify.same("x", h, a, [np.nan, 2, 3], 1e-6)


def test_changed_artifact_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze, "ROOT", tmp_path)
    file = tmp_path / "weights"
    file.write_bytes(b"checkpoint")
    hashes = freeze.sha([file])
    freeze.verify(hashes)
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights"):
        freeze.verify(hashes)
