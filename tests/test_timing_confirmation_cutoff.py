"""Causality of the frozen policies under a different valid future, without scoring."""

import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.distributional_bellman import study
from experiments.math_exp.control_exp.timing_confirmation import replay
from experiments.math_exp.control_exp.timing_confirmation.prospective.confirm import load_models
from kairos.min_block_fee import decode_action
from kairos.temporal import _forming_child_base_fee
from tests.timing_confirmation_fixture import make_fixture


def _changed_future(blocks, at):
    changed = blocks.copy()
    later = changed.index > at
    changed.loc[later, "gas_used"] = changed.gas_limit[later] - changed.gas_used[later]
    changed.loc[later, "tx_count"] = 100
    changed.loc[later, "effective_priority_fee_per_gas_p50"] = 1
    changed.loc[later, "effective_priority_fee_per_gas_p90"] = 2
    # B[at+1] is already determined by the unmodified parent at the cutoff.
    for j in range(at + 1, len(changed) - 1):
        changed.at[j + 1, "base_fee_per_gas"] = _forming_child_base_fee(
            int(changed.base_fee_per_gas[j]), int(changed.gas_used[j]), int(changed.gas_limit[j])
        )
    assert changed.base_fee_per_gas[at + 2] != blocks.base_fee_per_gas[at + 2]
    return changed


def test_future_cannot_change_predictions_or_actions_after_waits(tmp_path, monkeypatch):
    # A single batch per KAIROS head, containing paths where all policies wait four times.
    tape = pd.read_parquet(make_fixture(tmp_path) / "blocks.parquet")
    blocks = tape.iloc[1600:1800].reset_index(drop=True)
    models, fit = load_models()
    logits = {}

    def observe(output):
        logits[output.action_logits.shape[1]] = output.action_logits.numpy().copy()
        return decode_action(output)

    monkeypatch.setattr(study, "decode_action", observe)
    original = replay.decide(blocks, models, fit)
    baseline = logits.copy()
    common = np.flatnonzero(np.logical_and.reduce([o == 5 for o in original["offsets"].values()]))
    assert len(common)
    i = common[0]
    for step in range(4):
        j = i + step
        logits.clear()
        changed = replay.decide(_changed_future(blocks, 20 + j), models, fit)
        for arm in models:
            for key in ("prob", "signals"):
                np.testing.assert_array_equal(
                    original[key][arm][: j + 1], changed[key][arm][: j + 1]
                )
            assert not np.array_equal(original["prob"][arm][j + 1], changed["prob"][arm][j + 1])
            np.testing.assert_array_equal(
                original["q"][arm][i, : step + 1], changed["q"][arm][i, : step + 1]
            )
            assert changed["offsets"][arm][i] > step + 1
        # A vote for the last class advances the parent before the following head.
        for k in (5, 4, 3, 2):
            np.testing.assert_array_equal(logits[k][: j + 1], baseline[k][: j + 1])
        assert logits[5 - step][j].argmax() == 4 - step
        assert changed["offsets"]["kairos"][i] > step + 1
