"""Reproduce the two frozen predictors under complete control on the local July cohort."""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..end_to_end import bellman
from ..timing_confirmation import freeze as timing
from . import analysis, features, replay, solver, verify_scores

OUT = Path("outputs/control_exp/full_control")
DOC = Path("docs/math_dev")
PROTO = DOC / "protocollo_controllo_candidati.md"
PROTOCOL_SHA = "400739dff0a1a715ffbfea00a19e4c58b35197d47be40a304dde1c99df0d10b4"
HERE = Path(__file__).resolve().parent
OLD = OUT.parent / "end_to_end"
PREV = OUT.parent / "e2e_validation"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def input_hashes():
    lock = timing.read(timing.MANIFEST)
    paths = [
        PROTO,
        timing.MANIFEST,
        DOC / "manifest_integrazione_timing.json",
        HERE.parent / "timing_confirmation/prospective/confirm.py",
        PREV / "frozen_audit/before.json",
        OLD / "rolling/reproducibility.json",
        OUT.parent / "paper_timing/kairos_ethereum_actions.json",
        timing.TAPE / "blocks.parquet",
        timing.TAPE / "manifest.json",
        Path("uv.lock"),
        OLD / "cohort/manifest.json",
        PREV / "manifest.json",
        PREV / "economics/validation/selection.json",
        OUT.parent / "paper_timing/kairos_ethereum_actions.parquet",
        OLD / "cohort/blocks.parquet",
        OLD / "cohort/episodes.parquet",
        OLD / "rolling_actions.parquet",
        OLD / "execution/configuration.json",
        OLD / "execution/hazard_surface.parquet",
        PREV / "survival/selection.json",
        PREV / "survival/surface.parquet",
        bellman.PILOT / "phase7_5/configuration.json",
        bellman.PILOT / "phase7_3/critical_kernel_metadata.json",
        bellman.PILOT / "phase7_3/critical_candidate_models.json",
        timing.TEST / "activity.npy",
        timing.TEST / "base.npy",
    ]
    paths += [
        timing.LOCK,
        timing.WINNER,
        timing.OUTPUT / "selection.json",
        timing.OUTPUT / "combination_64_price.pkl",
        timing.OUTPUT / "fit_64.pkl",
        timing.OUTPUT / "fit_64.json",
        timing.VAL / "activity.pt",
        timing.OUT / "activity.pkl.gz",
    ]
    paths += [
        timing.ASSETS / n for n in ["manifest.json", *(f"ethereum-k{k}.pte" for k in (5, 4, 3, 2))]
    ]
    paths += [
        PREV / "survival" / f"predictions_{split}.parquet" for split in ("validation", "test")
    ]
    paths += [
        PREV / "economics" / split / f"{env}.parquet"
        for split in ("validation", "test")
        for env in ("original", "improved")
    ]
    paths += [Path(p) for p in lock["source_sha256"]]
    paths += [*HERE.glob("*.py"), *legacy_code(), *Path("tests").glob("test_full_control*.py")]
    actual = {os.path.relpath(p): sha(p) for p in sorted(set(paths))}
    previous = timing.read(PREV / "manifest.json")["files"]
    legacy = timing.read(PREV / "frozen_audit/before.json")
    expected = {
        **timing.read(DOC / "manifest_integrazione_timing.json")["integration_sha256"],
        **lock["input_sha256"],
        **lock["reference_only_sha256"],
        **lock["source_sha256"],
        **previous,
        **legacy,
        str(PROTO): PROTOCOL_SHA,
    }
    for path in actual.keys() & expected.keys():
        if actual[path] != expected[path]:
            raise ValueError(f"Frozen file changed: {path}")
    if (
        timing.read(PREV / "economics/validation/selection.json")["selected"]["rising"]
        != "rise_30_300m"
    ):
        raise ValueError("Frozen baseline changed")
    return actual


def legacy_code():
    root = HERE.parent
    return [
        *root.joinpath("end_to_end").glob("*.py"),
        *root.joinpath("e2e_validation").glob("*.py"),
        root / "paper_timing_metrics.py",
        root / "paper_timing_policy.py",
    ]


def checked(frame, origins, name, fees, bids, penalty):
    """Independent balance from conditional survival differences and actual child headers."""
    np.testing.assert_array_equal(frame.origin, origins)
    assert frame.policy.eq(name).all() and (np.diff(bids, axis=1) >= 0).all()
    hazards = frame[analysis.PROB].to_numpy()
    remaining = np.cumprod(1 - hazards, axis=1)
    mass = -np.diff(remaining, prepend=1.0, axis=1)
    np.testing.assert_allclose(frame[analysis.INC], mass, rtol=0, atol=1e-14)
    np.testing.assert_allclose(frame.inclusion, mass.sum(axis=1), rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        frame.paid, (mass * (fees + np.maximum(0, bids))).sum(axis=1) / 1e9, rtol=0, atol=2e-14
    )
    np.testing.assert_allclose(frame.penalty, remaining[:, -1] * penalty / 1e9, rtol=0, atol=2e-14)
    np.testing.assert_allclose(frame.objective, frame.paid + frame.penalty, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        frame.no_submit + frame.pending + frame.inclusion, 1, rtol=0, atol=1e-14
    )


def compute(stage, models, envs):
    start = time.perf_counter()
    pilot = stage == "pilot"
    split = "validation" if pilot else stage
    origins, common, blocks = replay.load_cohort(split, pilot=pilot)
    proof = dict(stage=stage, origins=len(origins), first=int(origins[0]), last=int(origins[-1]))
    bands, states, fees = features.candidate_states(blocks, origins, models, audit=proof)
    market = time.perf_counter()
    plans = {}
    for sigma in (4,) if pilot else (4, 3, 5):
        for arm, model in models.items():
            name = arm if sigma == 4 else f"{arm}_m{sigma}"
            bids = solver.paths(model, bands, states[arm], fees, sigma)
            plans[name] = (bids, sigma)
            if stage != "test" and sigma == 4:
                fine = solver.paths(model, bands, states[arm], fees, sigma, fine=True)
                proof[arm + "_fine_changed_paths"] = int((bids != fine).any(axis=1).sum())
    for name, bids in replay.baseline_plans(origins, blocks, replay.penalty_wei()).items():
        plans[name] = (bids, 4)
    solved = time.perf_counter()
    child_gas = np.stack([blocks.loc[origins + i, "gas_used"] for i in range(1, 6)], axis=1)
    frames = []
    for env_name, env in dict(envs, history_fixed_tape=envs["history"]).items():
        for name, (bids, sigma) in plans.items():
            penalty = replay.penalty_wei(sigma)
            table = replay.score(
                env,
                origins,
                common,
                blocks,
                bids,
                penalty,
                name,
                can_include=(child_gas >= 21000) if env_name == "history_fixed_tape" else None,
            )
            checked(table, origins, name, fees, bids, penalty)
            table["price_band"] = bands + 1
            table["evaluator"] = env_name
            table["M_wei"] = penalty
            table["impossible_mass"] = (table[analysis.INC].to_numpy() * (child_gas < 21000)).sum(
                axis=1
            )
            table["submit_nonzero"] = table.submit_step.replace(0, np.nan)
            if name.split("_")[0] in models:
                arm = name.split("_")[0]
                for i in range(5):
                    table[f"state_{i + 1}"] = states[arm][:, i]
            frames.append(table)
    combined = pd.concat(frames, ignore_index=True)
    if combined.duplicated(["evaluator", "policy", "origin"]).any():
        raise AssertionError("Duplicated economic observations")
    proof.update(
        feature_seconds=market - start,
        decision_seconds=solved - market,
        evaluation_seconds=time.perf_counter() - solved,
        rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        measured_total_seconds=time.perf_counter() - start,
    )
    return combined, proof


def run(resume):
    OUT.mkdir(exist_ok=True, parents=True)
    inputs = input_hashes()
    lock = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    models = features.load_models()
    envs = replay.load_evaluators()
    stages = {}
    feature_path, legacy_path = OUT / "feature_audit.json", OUT / "archived_replay.json"
    write_json(feature_path, features.audit_inputs())
    write_json(legacy_path, replay.verify_archived_replay())
    outputs = {str(p): sha(p) for p in (feature_path, legacy_path)}
    for stage in ("pilot", "validation", "test"):
        dest = OUT / stage
        dest.mkdir(exist_ok=True)
        data = dest / "origins.parquet"
        receipt = dest / "run.json"
        rule_path = OUT / "validation/matching.json"
        rule_sha = sha(rule_path) if stage == "test" else None
        if resume and receipt.exists():
            proof = timing.read(receipt)
            if (
                proof["inputs"] != lock
                or proof["origins_sha256"] != sha(data)
                or proof["matching_sha256"] != rule_sha
            ):
                raise ValueError(f"{stage} checkpoint changed; run without --resume to regenerate")
            frame = pd.read_parquet(data)
        else:
            frame, proof = compute(stage, models, envs)
            tmp = data.with_suffix(".tmp")
            frame.to_parquet(tmp, index=False, compression="zstd")
            tmp.replace(data)
            proof.update(inputs=lock, origins_sha256=sha(data), matching_sha256=rule_sha)
            write_json(receipt, proof)
        stages[stage] = proof
        if stage == "validation":
            write_json(rule_path, analysis.freeze(frame))
        if stage != "pilot":
            analysis.analyze(frame, timing.read(rule_path), dest)
            analysis.factual_coverage(
                frame, dest, PREV / "survival" / f"predictions_{stage}.parquet"
            )
        if stage == "test":
            from .figure import plot

            plot(dest)
        print(
            f"{stage}: {proof['origins']} origins, {proof['measured_total_seconds']:.2f} s",
            flush=True,
        )
        outputs.update({str(p): sha(p) for p in sorted(dest.iterdir()) if p.is_file()})
        del frame
    direct = OUT / "direct_scores.json"
    write_json(direct, verify_scores.run())
    outputs[str(direct)] = sha(direct)
    write_json(
        OUT / "manifest.json",
        dict(
            protocol=PROTOCOL_SHA,
            roles_utc=dict(
                evaluator_fit="2026-07-06..18",
                validation="2026-07-19 from parent 25568240",
                retrospective_evaluation="2026-07-20..21",
            ),
            primary=dict(
                evaluator="history",
                sigma=4,
                policies=list(analysis.PRIMARY),
                conditional_cost_unit="gwei/gas",
                gas_per_transfer=21000,
                deadline_blocks=5,
                reliability_tolerance=0.001,
                latency_tolerance_blocks=0.25,
            ),
            sensitivity=dict(
                original="archived external evaluator",
                history_fixed_tape="archived physical guard; diagnostic added after primary replay",
            ),
            head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            platform=platform.platform(),
            runtime=timing.versions(),
            device="CPU",
            inputs=inputs,
            outputs=outputs,
            stages=stages,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="verify the completed split checkpoints before using them",
    )
    parser.add_argument(
        "--verify", action="store_true", help="verify code, inputs and all published split products"
    )
    args = parser.parse_args()
    if args.verify:
        receipt = timing.read(OUT / "manifest.json")
        if input_hashes() != receipt["inputs"] or any(
            sha(Path(p)) != v for p, v in receipt["outputs"].items()
        ):
            raise ValueError("Manifest verification failed")
        print(f"PASS {len(receipt['inputs'])} inputs, {len(receipt['outputs'])} output files")
    else:
        run(args.resume)
