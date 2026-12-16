"""Price locked checkpoints first on validation, then on development test."""

import json

import numpy as np
import pandas as pd
import torch

from ..end_to_end import bellman
from ..full_control import features, solver
from ..paper_timing_ml import digest
from ..version_validation.replay import environments
from . import analysis, data, kernel, parity, train
from .policy import CFG, OUT, UNIT, Policy, menu
from .replay import Evaluator


def checkpoint(key, record, tape, ev, tips, m):
    path = OUT / "checkpoints" / (key + ".pt")
    assert digest(path) == record["sha256"]
    ck = torch.load(path, weights_only=True)
    assert ck["identity"]["key"] == key and ck["identity"]["tips"] == tips.tolist()
    best = ck["best"]
    assert best["step"] == record["step"]
    net = Policy(len(tips))
    net.load_state_dict(best["net"])
    enc = None
    if best["enc"] is not None:
        enc = data.encoder()
        enc.load_state_dict(best["enc"])
    return train.predict(net, enc, record["arm"], tape, ev, tips, m, best["temp"])


def sensitivity(old, frame, tape, m, key, scenario):
    """External checks at M4 only. Never feed their outputs back to the policies."""
    q = frame[[f"visible_{i}" for i in range(1, 6)]].to_numpy()
    pi, _ = old.hazards(tape["origins"], q)
    hist = frame[[f"p_{i}" for i in range(1, 6)]].to_numpy()
    gate = tape["gas"] >= bellman.L
    for mode, hazard in [("original", pi), ("history_fixed_tape", hist * gate)]:
        live = np.cumprod(1 - hazard, axis=1)
        inc = -np.diff(live, prepend=1.0, axis=1)
        paid = (inc * (tape["fees"] + np.maximum(0, q))).sum(axis=1) / UNIT
        yield dict(
            key=key,
            scenario=scenario,
            model=mode,
            inclusion=inc.sum() / len(q),
            paid=paid.mean(),
            paid_if_included=paid.sum() / inc.sum() if inc.sum() else np.nan,
            blocks_if_included=(inc @ np.arange(1, 6)).sum() / inc.sum() if inc.sum() else np.nan,
            objective=paid.mean() + live[:, -1].mean() * m / UNIT,
            impossible_history_mass=frame.impossible_mass.sum(),
        )


def price(split, records, market):
    folder = OUT / "episodes" / split
    folder.mkdir(exist_ok=True, parents=True)
    tape = data.load(split)
    ev = Evaluator(tape["origins"])
    old = environments(ev.blocks)["original"]
    refs = ev.references(menu("M4")[0])
    parity_paths = np.load(OUT / f"parity_{split}.npz")
    np.testing.assert_array_equal(parity_paths["origins"], tape["origins"])
    hard_soft, stress, actions = [], [], []
    for arm, level, days, seed in analysis.roster(CFG):
        key = f"{arm}__{level}__{days}__{seed}"
        m, tips = menu(level)
        if arm in refs:
            plan = refs[arm]
        elif arm == "BK":
            plan = parity_paths["bk"]
        elif arm == "A":
            table = solver.action_scores(
                market, tape["bands"], tape["states"], tape["fees"], tips, m, kernel.curve()
            )
            plan = bellman.choose_paths(table, tips)
            if level == "M4":
                np.testing.assert_array_equal(plan, parity_paths["a"])
        else:
            plan, hard, soft = checkpoint(key, records[key], tape, ev, tips, m)
        if arm not in refs and not np.isin(plan, np.r_[-1, tips]).all():
            raise ValueError(f"{key}: off menu")
        plans, counts = np.unique(plan, axis=0, return_counts=True)
        for q, n in zip(plans, counts, strict=True):
            actions.append(dict(key=key, n=n, **{f"q_{i}": v for i, v in enumerate(q, 1)}))
        for scenario in ["instant"] if split == "validation" else ["instant", "delay_1"]:
            frame = ev.score(plan, m, key, delay=scenario == "delay_1")
            np.testing.assert_array_equal(frame.cutoff_ms, tape["cutoff_ms"])
            frame["band"] = tape["bands"] + 1
            frame["M_wei"] = m
            if scenario == "instant" and arm in analysis.LEARNED:
                np.testing.assert_allclose(frame.objective, hard, atol=1e-6, rtol=0)
                if split == "validation":
                    np.testing.assert_allclose(
                        frame.objective.mean(), records[key]["val_hard"], rtol=0, atol=1e-12
                    )
                hard_soft.append(
                    dict(
                        split=split,
                        key=key,
                        step=records[key]["step"],
                        hard=frame.objective.mean(),
                        soft=soft.mean(),
                        hard_minus_soft=(hard - soft).mean(),
                        max_replay_error=np.abs(frame.objective - hard).max(),
                    )
                )
            if days == 13 and level == "M4" and split == "test":
                stress.extend(sensitivity(old, frame, tape, m, key, scenario))
            dest = folder / f"{key}__{scenario}.parquet"
            tmp = dest.with_suffix(".tmp")
            frame.to_parquet(tmp, index=False, compression="zstd")
            tmp.replace(dest)
        if arm == "A":
            print(split, level, len(tips), "tips", flush=True)
    pd.DataFrame(actions).to_csv(OUT / f"azioni_{split}.csv", index=False)
    if stress:
        pd.DataFrame(stress).to_csv(OUT / "sensibilita.csv", index=False)
    return hard_soft


def run():
    data.prepare()
    records = {r["key"]: r for r in json.loads((OUT / "training.json").read_text())}
    assert len(records) == 60
    market = features.load_models()["activity"]
    hard_soft = price("validation", records, market)
    analysis.analyze(CFG, freeze_only=True)
    print("Matching locked", digest(OUT / "matching.json"), flush=True)
    parity.run("test")
    hard_soft.extend(price("test", records, market))
    pd.DataFrame(hard_soft).to_csv(OUT / "soft_hard.csv", index=False)
    pd.DataFrame(records.values()).to_csv(OUT / "seed.csv", index=False)
    analysis.analyze(CFG)


if __name__ == "__main__":
    run()
