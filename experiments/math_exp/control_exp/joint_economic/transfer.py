"""Reprice validation-locked mixtures on alternative surfaces, without new matching."""

import json

import numpy as np
import pandas as pd
import torch

from ..end_to_end import bellman
from ..full_control import features
from ..paper_timing_ml import digest
from ..version_validation.replay import environments
from . import data, kernel
from .policy import CFG, OUT, UNIT, Policy, menu
from .replay import Evaluator


def matched(tape, old, rules):
    fields = [f"visible_{i}" for i in range(1, 6)]
    for scenario in ("instant", "delay_1"):

        def account(key, scenario=scenario):
            frame = pd.read_parquet(OUT / f"episodes/test/{key}__{scenario}.parquet")
            np.testing.assert_array_equal(frame.origin, tape["origins"])
            q = frame[fields].to_numpy()
            original, _ = old.hazards(tape["origins"], q)
            physical = tape["gas"] >= bellman.L
            hist = frame[[f"p_{i}" for i in range(1, 6)]].to_numpy()
            internal = (
                bellman.inclusion(np.maximum(0, q), 0, 0, 0, kernel.curve()) * (q >= 0) * physical
            )
            out = {}
            for name, p in [
                ("history", hist),
                ("history_fixed_tape", hist * physical),
                ("original", original),
                ("priority_log_tape", internal),
            ]:
                mass = -np.diff(np.cumprod(1 - p, axis=1), prepend=1.0, axis=1)
                paid = mass * (tape["fees"] + np.maximum(q, 0)) / UNIT
                out[name] = np.array(
                    [mass.sum(), paid.sum(), (mass @ np.arange(1, 6)).sum()]
                ) / len(q)
            return out

        base = account("A__M4__13__0")
        for rule in rules:
            if rule["comparator"] != "A" or rule["method"] == "outside":
                continue
            lo, hi = account(rule["left"]), account(rule["right"])
            w = rule["weight"]
            for name, ref in base.items():
                selected = (1 - w) * lo[name] + w * hi[name]
                inc = selected[0] - ref[0]
                delta, wait = selected[1:] / selected[0] - ref[1:] / ref[0]
                yield dict(
                    policy=rule["policy"],
                    seed=rule["seed"],
                    scenario=scenario,
                    model=name,
                    delta_inclusion=inc,
                    delta_wait=wait,
                    delta_paid_if_included=delta,
                    comparable=abs(inc) <= CFG["inclusion_tolerance"]
                    and abs(wait) <= CFG["wait_tolerance"],
                )


def coverage():
    path = OUT.parent / "e2e_validation/survival/predictions_test.parquet"
    assert digest(path) == json.loads(data.REFERENCE.read_text())["inputs"][str(path)]
    facts = pd.read_parquet(path, columns=["parent_height", "q_wei", "population"])
    fresh = pd.MultiIndex.from_frame(
        facts.query("population=='fresh'")[["parent_height", "q_wei"]]
    ).unique()
    pending = pd.MultiIndex.from_frame(
        facts.query("population=='pending'")[["parent_height", "q_wei"]]
    ).unique()
    assert len(fresh) and len(pending)
    for path in sorted((OUT / "episodes/test").glob("*__M4__13__*__instant.parquet")):
        frame = pd.read_parquet(path)
        key = frame.policy.iloc[0]
        for j in range(1, 6):
            bid = frame[f"q_{j}"]
            keys = pd.MultiIndex.from_arrays([frame.origin + j - 1, bid])
            for group, mask, archive in [
                ("fresh", frame.submit_step == j, fresh),
                ("pending", (frame.submit_step > 0) & (frame.submit_step < j), pending),
            ]:
                yield dict(
                    key=key,
                    step=j,
                    population=group,
                    opportunities=int(mask.sum()),
                    exact_parent_tip=int((mask & keys.isin(archive)).sum()),
                )


def run():
    tape = data.load("test")
    old = environments(Evaluator(tape["origins"]).blocks)["original"]
    rules = json.loads((OUT / "matching.json").read_text())
    pd.DataFrame(matched(tape, old, rules)).to_csv(OUT / "trasporto.csv", index=False)
    pd.DataFrame(coverage()).to_csv(OUT / "copertura.csv", index=False)
    # B is also measurable inside the Bellman model because it only needs cells.
    market = features.load_models()["activity"]
    m, tips = menu("M4")
    for seed in CFG["seeds"]:
        ck = torch.load(OUT / f"checkpoints/B__M4__13__{seed}.pt", weights_only=True)["best"]
        net = Policy(len(tips))
        net.load_state_dict(ck["net"])
        dest = OUT / f"parity_B_{seed}.json"
        proof = kernel.audit(market, tape, tips, m, net.double(), ck["temp"], dest)
        dest.write_text(json.dumps(proof, indent=2) + "\n")
        frame = pd.read_parquet(OUT / f"episodes/test/B__M4__13__{seed}__instant.parquet")
        np.testing.assert_array_equal(
            np.load(dest.with_suffix(".npz"))["bk"], frame[[f"q_{i}" for i in range(1, 6)]]
        )


if __name__ == "__main__":
    run()
