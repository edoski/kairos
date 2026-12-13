import json

import pandas as pd
import pytest

from experiments.math_exp.control_exp.temporal_bellman import selection as sel


@pytest.fixture(autouse=True)
def synthetic_window(monkeypatch):
    monkeypatch.setitem(sel.data.PAPER_WINDOWS, "training", (0, 1023))


def _scores(directory, extra=()):
    protocol = directory / "protocol.md"
    protocol.write_text("Synthetic selection fixture")
    contract = dict(
        protocol=str(protocol),
        protocol_sha256=sel.data.digest(protocol),
        folds=["fold1", "fold2"],
        architectures=["tcn", "gru"],
        losses=["original", "joint"],
        grids=[32, 64],
        lag=20,
        conditional_lags=[50, 100],
        tie_wei=1000,
        fractional_ends=[50 / 1024, 270 / 1024, 510 / 1024, 1],
        purge=200,
    )
    (directory / "preregistration.json").write_text(json.dumps(contract))
    for arch, loss, lag, n1 in [
        *sel._roster(contract, extra),
        ("mlp", "original", 20, 32),
        ("mlp", "original", 20, 64),
    ]:
        m = "mlp" if arch == "mlp" else sel.model_name(arch, loss, lag)
        for f, n in zip(("fold1", "fold2"), (20, 40), strict=True):
            # The cheapest candidate wins by 600 wei, but fluctuates more against its matched MLP.
            mean = {
                "mlp": 40000,
                "tcn_original_l20": 31000 if f == "fold1" else 37000,
                "gru_joint_l20": 35600,
                "gru_joint_l50": 33000,
                "gru_joint_l100": 35100,
            }.get(m, 39800)
            path = directory / "results" / f / f"{m}_g{n1}" / "score.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            row = dict(
                model=m,
                arch=arch,
                loss=loss,
                lag=lag,
                n1=n1,
                split=f,
                n=n,
                fit_n=50 if f == "fold1" else 270,
                fit_last_height=49 if f == "fold1" else 269,
                first_height=250 if f == "fold1" else 470,
                last_height=269 if f == "fold1" else 509,
                cost_wei=mean,
                cost_sum_wei=n * mean,
                crps=0.32 if m == "mlp" else 0.30,
            )
            path.write_text(json.dumps(row))


def test_open_gate_ranking_and_immutable_inputs(tmp_path):
    _scores(tmp_path)
    gate = sel.select("gate", tmp_path)
    assert gate["open"] and gate["winner"] == "gru_joint_l20_g32"
    with pytest.raises(ValueError, match="missing"):
        sel.select("nominate", tmp_path)
    _scores(tmp_path, [("gru", "joint", lag) for lag in (50, 100)])
    win = sel.select("nominate", tmp_path)
    assert win["winner"] == "gru_joint_l50_g32"
    assert sel.select("nominate", tmp_path) == win
    rank = pd.read_csv(tmp_path / "ranking.csv")
    assert len(rank) == 12 and rank.selected.sum() == 1
    assert rank.loc[rank.name == "tcn_original_l20_g32", "pooled_cost_wei"].item() == 35000
    path = tmp_path / "results/fold1/mlp_g32/score.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="immutable selection differs"):
        sel.select("nominate", tmp_path)


def test_closed_gate_and_strict_improvement(tmp_path):
    _scores(tmp_path)
    for n1 in (32, 64):
        path = tmp_path / f"results/fold2/gru_joint_l20_g{n1}/score.json"
        row = json.loads(path.read_text())
        row["crps"] = 0.32
        path.write_text(json.dumps(row))
    gate = sel.select("gate", tmp_path)
    assert gate["lower_cost"] == [True, True] and gate["lower_crps"] == [True, False]
    assert not gate["open"]
    assert sel.select("nominate", tmp_path)["winner"] == gate["winner"]
    path = tmp_path / "results/fold1/unregistered/score.json"
    path.parent.mkdir()
    path.write_text("{}")
    with pytest.raises(ValueError, match="unexpected"):
        sel.select("nominate", tmp_path)


def test_registered_height_cohort(tmp_path):
    _scores(tmp_path)
    path = tmp_path / "results/fold1/mlp_g32/score.json"
    score = json.loads(path.read_text())
    score["first_height"] += 1
    path.write_text(json.dumps(score))
    with pytest.raises(ValueError, match="registered contiguous purged cohort"):
        sel.select("gate", tmp_path)
