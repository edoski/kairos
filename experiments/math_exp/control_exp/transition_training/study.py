"""Offline comparison with frozen July provenance. Run via run.sh from the repository."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..end_to_end import bellman as b
from ..full_control import features, replay
from ..full_control.study import sha, write_json
from ..timing_confirmation import freeze as f
from ..version_validation.replay import environments
from . import data, inclusion, learn, metrics, parity
from .data import CFG, HERE


def plans(out, panel, selected, tips, blocks, curve, params, split):
    plans = {"empirical": b.choose_paths(panel.base, tips)}
    # Along a fixed survivor path each admissible action cost is affine in
    # the group probability. Agreement at both endpoints certifies the interval.
    stable = np.ones(len(panel.h), dtype=bool)
    for sign in (-1, 1):
        p = panel.prob
        z = np.expm1(2 * sign)
        change = p * (1 - p) * z / (1 + p * z)
        extreme = b.choose_paths(panel.base + change[..., None] * panel.slope, tips)
        stable &= (extreme == plans["empirical"]).all(axis=1)
    diagnostics = []
    checkpoints = {"neutral": torch.zeros(64, dtype=torch.float64)}
    for name in selected:
        ck = torch.load(out / f"{name}.pt", weights_only=True)
        assert selected[name] == ck["epoch"]
        checkpoints[name] = ck["theta"]
    for name, theta in checkpoints.items():
        prob, scores = learn.solve(panel, theta)
        plan = b.choose_paths(scores.numpy(), tips)
        plans[name] = plan
        diagnostics.append(
            dict(
                split=split,
                policy=name,
                bce=float(
                    torch.nn.functional.binary_cross_entropy(prob, torch.as_tensor(panel.label))
                ),
                brier=float(np.mean((prob.numpy() - panel.label) ** 2)),
                mean_abs_shift=float(abs(prob.numpy() - panel.prob).mean()),
                paths_stable_at_both_bounds=int(stable.sum()),
                paths=len(stable),
                mean_abs_score_shift_wei=np.mean(abs(scores.numpy() - panel.base)),
                exact_edge_absent=panel.unsupported.mean(),
                fallback=np.mean((panel.prob == 0) | (panel.prob == 1)),
            )
        )
        if name == "economic":
            adjusted = inclusion.adjust(
                scores.numpy(), panel.fees, tips, blocks, panel.h, curve, params
            )
            plans["economic_state"] = b.choose_paths(adjusted, tips)
            offset = dict(params, state=[params["intercept"][0], 0.0, 0.0])
            intercept = inclusion.adjust(
                scores.numpy(), panel.fees, tips, blocks, panel.h, curve, offset
            )
            plans["economic_intercept"] = b.choose_paths(intercept, tips)
        np.testing.assert_array_equal(plan[stable], plans["empirical"][stable])
    np.testing.assert_array_equal(plans["neutral"], plans["empirical"])
    pd.DataFrame(diagnostics).to_csv(out / f"transition_{split}.csv", index=False)
    return plans


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(HERE / "config.json", out / "config.json")
    inputs = data.check_inputs()
    models = features.load_models()
    penalty, tips = b.parameters(4)
    curve = b.read_config(b.PILOT / "phase7_3/critical_candidate_models.json")["models"][
        "priority_log"
    ]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    receipt = dict(
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        versions=f.versions(),
        inputs=inputs,
        config=sha(out / "config.json"),
        tips_wei=tips.tolist(),
        penalty_wei=penalty,
        curve=curve,
        source={
            str(p.relative_to(f.ROOT)): sha(p)
            for p in [
                *HERE.glob("*.py"),
                HERE / "run.sh",
                HERE / "config.json",
                *f.ROOT.glob("tests/test_transition_*.py"),
                HERE.parent / "version_validation/replay.py",
            ]
        },
    )
    write_json(out / "freeze.json", receipt)
    parity_result = parity.check(models)
    write_json(out / "parity.json", parity_result)
    print("parity", parity_result, flush=True)
    _, common, blocks = replay.load_cohort("validation")
    env = environments(blocks)["history"]
    train = data.prepare("train", models, blocks, tips, penalty, curve)
    smoke = learn.smoke(train, tips, penalty, env, common, blocks)
    write_json(out / "smoke.json", smoke)
    print("smoke", smoke, flush=True)
    valid = data.prepare("validation", models, blocks, tips, penalty, curve)
    selected = learn.train(out, train, valid, tips, penalty, env, common, blocks)
    write_json(out / "selected.json", selected)
    assert all(min(k["used"]) >= b.L for k in models["activity"]["kernels"])
    theta = torch.load(out / "economic.pt", weights_only=True)["theta"]
    cross = parity.nonneutral(
        valid,
        models,
        blocks,
        theta.numpy(),
        learn.solve(valid, theta)[1].numpy(),
        tips,
        penalty,
        curve,
    )
    write_json(out / "parity_tilted.json", cross)
    params = inclusion.fit(out, blocks, train.h, valid.h, curve)
    val_plans = plans(out, valid, selected, tips, blocks, curve, params, "validation")
    val_folder = out / "validation"
    val_folder.mkdir()
    metrics.evaluate(
        val_folder, valid.h, common.loc[valid.h], blocks, val_plans, env, penalty, CFG["seeds"][0]
    )
    summary = (
        pd.read_csv(val_folder / "summary.csv").query("scenario=='instant'").set_index("policy")
    )
    summary = summary[["fee_included_gwei", "inclusion_pct", "wait_blocks"]]
    delta = summary.loc["economic_state"] - summary.loc["economic"]
    passed = bool(
        params["stable"]
        and delta.fee_included_gwei < 0
        and abs(delta.inclusion_pct) <= 0.1
        and abs(delta.wait_blocks) <= 0.25
    )
    gate = dict(
        stable=params["stable"],
        passed=passed,
        delta_fee=delta.fee_included_gwei,
        delta_pp=delta.inclusion_pct,
        delta_wait=delta.wait_blocks,
        checkpoints={p.name: sha(p) for p in out.glob("*.pt")},
    )
    write_json(out / "validation_gate.json", gate)
    print("validation", gate, flush=True)
    origins, common, blocks = replay.load_cohort("test")
    np.testing.assert_array_equal(origins, data.origins_for("test"))
    test = data.prepare("test", models, blocks, tips, penalty, curve)
    test_plans = plans(out, test, selected, tips, blocks, curve, params, "test")
    inclusion.diagnose(out, blocks, origins, curve, params, "test")
    metrics.evaluate(out, origins, common, blocks, test_plans, env, penalty, CFG["seeds"][0])
    f.verify(inputs)
    f.verify(receipt["source"])
    write_json(
        out / "manifest.json",
        dict(
            **receipt,
            selected=selected,
            gate=gate,
            outputs={
                str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
