"""Read-only reproduction of historical full control, separate from policy training."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..e2e_validation.economics import reduce_table
from ..end_to_end import bellman
from ..full_control import analysis, features, replay, solver, study
from ..penalty_frontier import experiment as frontier

OUT = study.OUT.parent / "joint_economic/reference"
SWEEP = frontier.HERE / "results"
SWEEP_SHA = "06b48ae878234edf742bf96669af02d005a3d7a324d783a056f348ceb51f64b2"


def fixture():
    """Two remaining slots. Small integer prices coincide with exact lattice nodes."""
    kernel = dict(
        prob=np.array([[[0, 0.5], [0.5, 0]], [[0, 0], [0, 1]]]),
        used=np.array([0, 50_000]),
        limit=np.array([100_000, 100_000]),
    )
    model = dict(kernels=[kernel], price_cuts=[])
    # Feasible marks include with probability 1/2 or 2/3 for q=0 or 1.
    curve = dict(features=["log_q"], beta=[0, 1], center=[0], scale=[1])
    tips = np.array([0, 1])
    state = np.array([[0] * 5, [0] * 4 + [1], [1] * 5])
    fees = np.array([[16] * 5, [16] * 4 + [14], [24] * 5])
    score = solver.action_scores(model, [0] * 3, state, fees, tips, 19, curve)
    # Empty child: no hit, price 14, raise 0 to 1. Target child: price 16,
    # keep 0 if possible, otherwise the previous bid 1 is binding.
    after_empty = (2 * 15 + 19) / 3
    keep_zero = 16 / 4 + 3 * 19 / 4
    keep_one = 17 / 3 + 2 * 19 / 3
    wait = (after_empty + keep_zero) / 2
    send_zero = after_empty / 2 + (16 + keep_zero) / 4
    send_one = after_empty / 2 + (2 * 17 + keep_one) / 6
    np.testing.assert_allclose(score[0, 4], [19, keep_zero, keep_one], rtol=0, atol=1e-12)
    np.testing.assert_allclose(score[1, 4], [19, 16.5, after_empty], rtol=0, atol=1e-12)
    np.testing.assert_allclose(score[0, 3], [wait, send_zero, send_one], rtol=0, atol=1e-12)
    plans = bellman.choose_paths(score, tips)
    np.testing.assert_array_equal(plans[:, -2:], [[0, 0], [0, 1], [-1, -1]])
    return dict(wait=wait, send_zero=send_zero, send_one=send_one, bids=plans.tolist())


def compare(actual, archived):
    keys = list(actual)
    left = np.asarray(list(actual.values()), float)
    right = archived[keys].to_numpy(dtype=float)
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-10, equal_nan=False)
    return float(np.max(np.abs(left - right)))


def historical(split, models, env, proof):
    origins, common, blocks = replay.load_cohort(split)
    bands, states, fees = features.candidate_states(blocks, origins, models, audit=proof)
    folder = study.OUT / split
    previous = pd.read_parquet(folder / "origins.parquet", filters=[("evaluator", "==", "history")])
    summary = pd.read_csv(folder / "frontier.csv").set_index(["evaluator", "policy"])
    checks = {}
    for family, model in models.items():
        for sigma in (4, 3, 5):
            name = family if sigma == 4 else f"{family}_m{sigma}"
            penalty, tips = bellman.parameters(sigma)
            plan = solver.paths(model, bands, states[family], fees, sigma)
            frame = replay.score(env, origins, common, blocks, plan, penalty, name)
            study.checked(frame, origins, name, fees, plan, penalty)
            old = previous.loc[previous.policy == name].sort_values("origin")
            np.testing.assert_array_equal(old[frontier.KEY], frame[frontier.KEY])
            np.testing.assert_array_equal(old.M_wei, penalty)
            np.testing.assert_array_equal(old.price_band, bands + 1)
            np.testing.assert_array_equal(old[[f"state_{i}" for i in range(1, 6)]], states[family])
            np.testing.assert_array_equal(old[analysis.Q], plan)
            values = frame[frontier.REPRO].to_numpy(float)
            reference = old[frontier.REPRO].to_numpy(float)
            np.testing.assert_allclose(values, reference, rtol=0, atol=1e-12, equal_nan=False)
            aggregate = reduce_table(frame, ["policy"]).drop(columns="policy").iloc[0].to_dict()
            aggregate["expected_raises_per_origin"] = float(frame.replacement_mass.mean())
            checks[name] = dict(
                penalty_wei=penalty,
                menu_size=len(tips),
                slots=plan.size,
                action_mismatches=0,
                max_row_error=float(abs(values - reference).max()),
                max_aggregate_error=compare(aggregate, summary.loc["history", name]),
                metrics=aggregate,
            )
    proof["checks"] = checks
    if split == "test":
        proof["capped_mlp"] = capped_mlp(
            models["base"], bands, states["base"], fees, env, origins, common, blocks
        )


def capped_mlp(model, bands, states, fees, env, origins, common, blocks):
    """Reuse selected M levels, comparing the original capped menu with archived M4-menu paths."""
    names = bellman.read_config(SWEEP / "selection.json")["selected"]
    paths = pd.read_parquet(SWEEP / "percorsi.parquet", columns=[*frontier.KEY, *names])
    summary = pd.read_csv(SWEEP / "sweep.csv").set_index("policy")
    curve = bellman.read_config(bellman.PILOT / "phase7_3/critical_candidate_models.json")[
        "models"
    ]["priority_log"]
    menu = bellman.parameters(5)[1]
    result = {}
    for name in names:
        ref = summary.loc[name]
        penalty = bellman.parameters(4)[0] if name == "M4" else round(ref.M_gwei * 1e9)
        tips = menu[menu <= penalty]
        scores = solver.action_scores(model, bands, states, fees, tips, penalty, curve)
        plan = bellman.choose_paths(scores, tips)
        frame = replay.score(env, origins, common, blocks, plan, penalty, name)
        study.checked(frame, origins, name, fees, plan, penalty)
        np.testing.assert_array_equal(paths[frontier.KEY], frame[frontier.KEY])
        np.testing.assert_array_equal(plan, np.stack(paths[name]))
        result[name] = dict(
            penalty_wei=penalty,
            menu_size=len(tips),
            action_mismatches=0,
            slots=plan.size,
            max_aggregate_error=compare(frontier.summary(frame), ref),
        )
    return result


def run(dest):
    proof = dict(fixture=fixture(), evaluator="history", fields=frontier.REPRO)
    frontier.check_inputs()
    manifest = study.OUT / "manifest.json"
    hashes = bellman.read_config(manifest)["outputs"]
    lock = SWEEP / "sha256.json"
    if study.sha(lock) != SWEEP_SHA:
        raise ValueError("Different penalty sweep manifest")
    files = {manifest: frontier.CFG["historical_manifest_sha256"], lock: SWEEP_SHA}
    for split in ("validation", "test"):
        for filename in ("origins.parquet", "frontier.csv"):
            path = study.OUT / split / filename
            files[path] = hashes[str(path)]
    for filename in ("selection.json", "sweep.csv", "percorsi.parquet"):
        files[SWEEP / filename] = bellman.read_config(lock)["results"][filename]
    for path, digest in files.items():
        if study.sha(path) != digest:
            raise ValueError(f"Different historical evidence: {path}")
    proof["sha256"] = {str(p.resolve().relative_to(bellman.ROOT)): sha for p, sha in files.items()}
    models, env = features.load_models(), replay.load_evaluators()["history"]
    for split in ("validation", "test"):
        proof[split] = {}
        historical(split, models, env, proof[split])
        print(split, "PASS", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    study.write_json(dest / "reproduction.json", proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", nargs="?", type=Path, default=OUT)
    run(parser.parse_args().dest)
