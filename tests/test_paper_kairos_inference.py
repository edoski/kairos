"""Verifiche incrociate del replay KAIROS sui pesi distribuiti nel repository."""

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.special import erf, expit

from experiments.math_exp.control_exp import paper_kairos_inference as paper

ROOT = Path(__file__).resolve().parents[1]


def _numpy_logits(weights, window):
    """Equazioni LSTM i,f,g,o e testa GELU in float64, indipendenti da torch.nn.LSTM."""
    inputs = window
    for layer in range(2):
        prefix = f"_l{layer}"
        bias = weights["lstm_bias_ih" + prefix] + weights["lstm_bias_hh" + prefix]
        hidden = np.zeros(len(bias) // 4)
        cell = hidden.copy()
        weight_h = weights["lstm_weight_hh" + prefix].reshape(len(bias), -1)
        weight_x = weights["lstm_weight_ih" + prefix].reshape(len(bias), -1)
        outputs = []
        for x in inputs:
            i, f, g, o = np.split(weight_x @ x + weight_h @ hidden + bias, 4)
            cell = expit(f) * cell + expit(i) * np.tanh(g)
            hidden = expit(o) * np.tanh(cell)
            outputs.append(hidden)
        inputs = outputs
    bias0 = weights["heads_action_0_bias"]
    projected = weights["heads_action_0_weight"].reshape(len(bias0), -1) @ hidden + bias0
    activated = projected * (1 + erf(projected / np.sqrt(2))) / 2
    bias3 = weights["heads_action_3_bias"]
    return weights["heads_action_3_weight"].reshape(len(bias3), -1) @ activated + bias3


@pytest.mark.parametrize("horizon", [2, 3, 4, 5])
def test_eager_logits_match_independent_equations_on_real_and_synthetic_windows(horizon):
    # Due finestre adiacenti del training e l'input sintetico dell'export ufficiale.
    contexts, assets = paper._contexts(ROOT, paper.TEST_FIRST - 500_000, paper.TEST_FIRST - 499_999)
    inputs = torch.cat((contexts, torch.linspace(-1, 1, 200).reshape(1, 20, 10)))
    weights = paper._named_weights((assets / f"ethereum-k{horizon}.pte").read_bytes())
    raw = {name: tensor.numpy().astype(np.float64) for name, tensor in weights.items()}
    expected = np.stack([_numpy_logits(raw, x.numpy()) for x in inputs])
    with torch.inference_mode():
        actual = paper._released_model(assets, horizon, 10)(inputs).action_logits.numpy()
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))


def test_cache_detects_changed_sources_and_corrupt_parquet(tmp_path, monkeypatch):
    fingerprints = {"weights": "a"}
    monkeypatch.setattr(paper, "_input_fingerprints", lambda _: fingerprints.copy())
    import pandas as pd

    fresh = pd.DataFrame({"parent_block": [12, 13], "action_k5": [0, 4]})
    calls = []

    def infer(root, first, last):
        calls.append((first, last))
        return fresh

    monkeypatch.setattr(paper, "kairos_actions", infer)
    for _ in range(2):
        pd.testing.assert_frame_equal(paper.load_kairos_actions(ROOT, tmp_path), fresh)
    assert len(calls) == 1
    fingerprints["weights"] = "b"
    paper.load_kairos_actions(ROOT, tmp_path)
    (tmp_path / "kairos_ethereum_actions.parquet").write_bytes(b"corrotto")
    paper.load_kairos_actions(ROOT, tmp_path)
    assert calls == [(paper.TEST_FIRST, paper.TEST_LAST)] * 3
