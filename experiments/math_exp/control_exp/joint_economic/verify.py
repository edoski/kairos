"""Artifact verification from the local checkout. Never read a reserved period."""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..paper_timing_ml import digest
from ..penalty_frontier.experiment import check_inputs
from . import analysis, data
from .policy import CFG, OUT, menu

HERE = Path("experiments/math_exp/control_exp/joint_economic")
MANIFEST = OUT / "manifest.json"


def audit():
    check_inputs()
    inputs = json.loads((data.OUT / "manifest.json").read_text())["inputs"]
    reference = json.loads((OUT / "reference/reproduction.json").read_text())
    inputs.update(reference["sha256"])
    data.f.verify(inputs)
    panel = pd.read_csv(OUT / "frontiera.csv")
    roster = list(analysis.roster(CFG))
    assert len(panel) == 3 * len(roster) == 219
    assert len(pd.read_csv(OUT / "soft_hard.csv")) == 120
    records = json.loads((OUT / "training.json").read_text())
    assert len(records) == 60
    for row in records:
        path = OUT / "checkpoints" / (row["key"] + ".pt")
        assert digest(path) == row["sha256"]
        ck = torch.load(path, weights_only=True)
        chosen = min((x["val_hard"], x["step"]) for x in ck["trace"] if "val_hard" in x)
        assert chosen == (row["val_hard"], row["step"]) and ck["step"] == CFG["steps"]
        assert row["first_grad"] > 0
        if row["arm"] == "D":
            assert row["encoder_delta"] > 0 and row["first_encoder_grad"] > 0
    q = [f"q_{i}" for i in range(1, 6)]
    for split in ("validation", "test"):
        d = data.load(split)
        for arm, level, days, seed in roster:
            m, tips = menu(level)
            key = f"{arm}__{level}__{days}__{seed}"
            for scenario in ["instant"] if split == "validation" else ["instant", "delay_1"]:
                t = pd.read_parquet(OUT / f"episodes/{split}/{key}__{scenario}.parquet")
                np.testing.assert_array_equal(t.origin, d["origins"])
                plan = t[q].to_numpy()
                assert np.all(np.diff(plan, axis=1) >= 0) and plan.max() <= m
                if arm in ("A", "BK", *analysis.LEARNED):
                    assert np.isin(plan, np.r_[-1, tips]).all()
                if scenario == "instant":
                    instant = plan
                    visible = plan
                else:
                    np.testing.assert_array_equal(instant, plan)
                    prev = np.column_stack((np.full(len(plan), -1), plan[:, :-1]))
                    visible = np.where(prev < 0, plan, prev)
                np.testing.assert_array_equal(t[[f"visible_{i}" for i in range(1, 6)]], visible)
                pi = t[[f"p_{i}" for i in range(1, 6)]].to_numpy()
                assert ((pi >= 0) & (pi <= 1)).all() and (pi[visible < 0] == 0).all()
                live = np.cumprod(1 - pi, axis=1)
                mass = -np.diff(live, prepend=1.0, axis=1)
                paid = (mass * (d["fees"] + np.maximum(visible, 0))).sum(1) / 1e9
                np.testing.assert_allclose(
                    t.objective, paid + live[:, -1] * m / 1e9, atol=2e-14, rtol=0
                )
                hit = mass.sum()
                row = panel[
                    (panel.split == split)
                    & (panel.scenario == scenario)
                    & (panel.policy == arm)
                    & (panel.level == level)
                    & (panel.seed == seed)
                    & (panel.days == days)
                ]
                assert len(row) == 1 and row.n.item() == len(t)
                np.testing.assert_allclose(row.inclusion.item(), hit / len(t), atol=1e-13, rtol=0)
                if hit:
                    np.testing.assert_allclose(
                        row.paid_if_included.item(), paid.sum() / hit, atol=1e-13, rtol=0
                    )
    contrasts = pd.read_csv(OUT / "appaiati.csv")
    assert contrasts.clusters.eq(14).all()
    # Independent first-hit reduction for both sides of each validation-locked mixture.
    check = pd.read_csv(OUT / "trasporto.csv").query("model=='history'")
    for item in check.itertuples():
        sel = contrasts[
            (contrasts.scenario == item.scenario)
            & (contrasts.seed == item.seed)
            & (contrasts.policy == item.policy)
            & (contrasts.comparator == "A")
            & (contrasts.kind == "matched")
        ].set_index("metric")
        np.testing.assert_allclose(
            sel.loc[["inclusion", "blocks_if_included", "paid_if_included"], "delta"],
            [item.delta_inclusion, item.delta_wait, item.delta_paid_if_included],
            atol=1e-13,
            rtol=0,
        )
        assert sel.comparable.eq(item.comparable).all()
    for name in ("validation", "test", "B_43", "B_44"):
        proof = json.loads((OUT / f"parity_{name}.json").read_text())
        assert proof["max_score_error_wei"] <= CFG["tolerance_wei"]
        assert proof["min_gap_all_floors_wei"] >= -CFG["tolerance_wei"]
    return inputs


def run(existing):
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    inputs = audit()
    sources = [
        *HERE.glob("*.py"),
        HERE / "run.sh",
        HERE / "config.json",
        *Path("tests").glob("test_joint_*.py"),
        Path("docs/math_dev/protocollo_economico_congiunto.md"),
    ]
    products = [
        p for p in OUT.rglob("*") if p.is_file() and p != MANIFEST and not p.name.startswith(".")
    ]
    for p in [
        "full_control/solver.py",
        "end_to_end/bellman.py",
        "full_control/replay.py",
        "full_control/analysis.py",
        "full_control/features.py",
        "temporal_bellman/encoders.py",
        "version_validation/replay.py",
        "e2e_validation/survival.py",
        "penalty_frontier/experiment.py",
    ]:
        sources.append(HERE.parent / p)
    report = dict(
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        pandas=pd.__version__,
        device="cpu",
        inputs=inputs,
        sources={str(p): digest(p) for p in sorted(sources)},
        products={str(p): digest(p) for p in sorted(products)},
    )
    if existing or MANIFEST.exists():
        if report != json.loads(MANIFEST.read_text()):
            raise ValueError("Source, environment or saved products changed")
    else:
        tmp = MANIFEST.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(MANIFEST)
    print("Verified", len(inputs), "inputs,", len(sources), "sources,", len(products), "products")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
