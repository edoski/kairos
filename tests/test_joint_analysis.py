import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.full_control import analysis as original
from experiments.math_exp.control_exp.joint_economic import analysis as study

CFG = json.loads(Path(study.__file__).with_name("config.json").read_text())


def _data(paid, inclusion):
    df = pd.DataFrame(0.0, index=range(4), columns=study.FIELDS)
    df["paid"] = paid
    df["inclusion"] = inclusion
    df["mass_steps"] = df.inclusion * [1, 2, 4, 5]
    df["objective"] = df.paid + 4 * (1 - df.inclusion)
    df["cutoff_ms"] = np.array([0, 0, 5, 9]) * 10_800_000 + np.arange(4)
    df["day"] = ["1970-01-01"] * 3 + ["1970-01-02"]
    return df


def _compare(a, b, kind="direct"):
    x, y = (f[study.FIELDS].assign(n=1).groupby(f.cutoff_ms // 10_800_000).sum() for f in (a, b))
    rows, daily = [], []
    study.paired(
        x.to_numpy(),
        y.to_numpy(),
        dict(kind=kind),
        study.draws(x.index * 10_800_000, CFG),
        rows,
        daily,
    )
    return pd.DataFrame(rows).set_index("metric"), pd.DataFrame(daily).set_index(["metric", "day"])


def test_pooled_bootstrap_agrees_with_original():
    a = _data([2, 4, 0.1, 9], [0.1, 1, 0.1, 0.3])
    b = _data([1, 1, 1, 2], [0.3, 1, 0.5, 0.2])
    observed, days = _compare(a, b)
    archived, by_day = [], []
    original.paired(a, b, dict(kind="direct"), archived, by_day)
    for row in archived:
        for field in ("left", "right", "delta", "lower", "upper", "clusters"):
            assert observed.at[row["metric"], field] == pytest.approx(row[field], abs=1e-12)
    for row in by_day:
        assert days.at[(row["metric"], row["day"]), "delta"] == pytest.approx(row["delta"])


def test_no_submit_keeps_unconditional_and_omits_cross_penalty_objective():
    a = _data(0, 0)
    b = _data(1, 1)
    direct, _ = _compare(a, b)
    assert direct.at["objective", "delta"] == pytest.approx(3)
    assert direct.at["inclusion", "lower"] == pytest.approx(-1)
    assert direct.at["paid_if_included", "valid_draws"] == 0
    assert np.isnan(direct.at["paid_if_included", "lower"])
    assert not direct.comparable.any()
    matched, _ = _compare(a, b, "matched")
    assert not {"penalty", "objective"}.intersection(matched.index)


def test_validation_freeze_and_delayed_mixture(tmp_path, monkeypatch):
    cfg = dict(
        CFG,
        out=str(tmp_path),
        days=[13],
        seeds=[43],
        levels={"M4": 4e9, "M3": 3e9},
        split={"counts": [0, 4, 4]},
    )
    rates = {"A": 0.95, "B": 0.99, "C": 0.99, "D": 0.90, study.ROLL: 0.80}

    def write(split, scenario, shift):
        dst = tmp_path / "episodes" / split
        dst.mkdir(parents=True, exist_ok=True)
        for arm, level, days, seed in study.roster(cfg):
            inc = rates.get(arm, 0.9) if level == "M4" else 0.91
            if arm == "B":
                inc -= shift
            frame = _data(inc**2, inc)
            frame["M_wei"] = m = cfg["levels"][level]
            frame["penalty"] = m / 1e9 * (1 - inc)
            frame["objective"] = frame.paid + frame.penalty
            frame["origin"] = np.arange(4) + (50 if split == "test" else 0)
            frame["band"] = 1
            frame["regime_base"] = frame["regime_fullness"] = "T1"
            frame["pending"] = 1 - inc
            frame.to_parquet(dst / f"{arm}__{level}__{days}__{seed}__{scenario}.parquet")

    write("validation", "instant", 0)
    study.analyze(cfg, freeze_only=True)
    file = tmp_path / "matching.json"
    frozen = file.read_text()
    rules = json.loads(frozen)
    assert rules[0]["weight"] == pytest.approx(0.5)
    assert rules[0]["mix_side"] == "left"
    assert next(r for r in rules if r["comparator"] == study.ROLL)["method"] == "outside"
    write("test", "instant", 0)
    write("test", "delay_1", 0.02)
    monkeypatch.setattr(study, "plot", lambda *_args: None)
    study.analyze(cfg)
    assert file.read_text() == frozen
    rows = (
        pd.read_csv(tmp_path / "appaiati.csv")
        .query("policy == 'B' and kind == 'matched' and metric == 'paid_if_included'")
        .set_index("scenario")
    )
    assert rows.at["instant", "left"] == pytest.approx((0.91**2 + 0.99**2) / (0.91 + 0.99))
    assert rows.at["delay_1", "left"] == pytest.approx((0.89**2 + 0.97**2) / (0.89 + 0.97))
    assert rows.at["instant", "comparable"] and not rows.at["delay_1", "comparable"]
    write("validation", "instant", 0.02)
    with pytest.raises(ValueError, match="Frozen weights"):
        study.analyze(cfg, freeze_only=True)
