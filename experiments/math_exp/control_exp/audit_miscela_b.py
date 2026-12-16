"""Audit offline dei piani B già scelti. Eseguire dalla radice con .venv/bin/python."""

# ruff: noqa: E402 -- resolve the checkout and limit numerical threads before imports
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.chdir(ROOT)
os.environ.update(
    MPLBACKEND="Agg",
    MPLCONFIGDIR="/tmp/kairos-mix-plot",
    OMP_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

from experiments.math_exp.control_exp.e2e_validation import survival
from experiments.math_exp.control_exp.end_to_end import bellman, execution
from experiments.math_exp.control_exp.joint_economic import analysis, data, kernel, train
from experiments.math_exp.control_exp.joint_economic.policy import CFG, OUT, Policy, menu, paths
from experiments.math_exp.control_exp.joint_economic.replay import Evaluator
from experiments.math_exp.control_exp.p50_audit import support as p50
from experiments.math_exp.control_exp.version_validation.replay import environments

BASE = OUT.parent
DEST = BASE / "audit_miscela_b"
CODE = Path(__file__).resolve().relative_to(ROOT)
ANCHOR = "5aadced6c8e41548121adf3a917136412de2b5eb6413c0851ae9dcc02ff84360"
COMP = ("A", "low", "two")
LEVEL = dict(A="M4", low="low", two="two")
SCENARIOS = ("instant", "delay_1")
MODELS = ("history", "priority_log", "original", "history_gas")
T = np.arange(1, 6)
N = 11928
eq = np.testing.assert_array_equal


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-12, rtol=0)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def cols(name):
    return [f"{name}_{t}" for t in T]


def key(k, seed=43):
    return "A__M4__13__0" if k == "A" else f"B__{k}__13__{seed}"


def ep(k, sc, split="test", seed=43):
    return pd.read_parquet(OUT / f"episodes/{split}/{key(k, seed)}__{sc}.parquet")


def lock():
    if not __debug__ or sha(OUT / "manifest.json") != ANCHOR:
        raise ValueError("Richieste asserzioni e archivio joint_economic congelato")
    master = read(OUT / "manifest.json")
    for section in ("inputs", "sources", "products"):
        for p, expected in master[section].items():
            if sha(p) != expected:
                raise ValueError(p)
    rules = [
        r for r in read(OUT / "matching.json") if r["policy"] == "B" and r["comparator"] == "A"
    ]
    assert [r["seed"] for r in rules] == [43, 44]
    w = rules[0]["weight"]
    assert w == rules[1]["weight"] == 0.1513358553464834
    weights = dict(A=1.0, low=1 - w, two=w)
    tape = data.load("test")
    h = tape["origins"]
    assert (len(h), h[0], h[-1]) == (N, 25572012, 25584540)
    ev = Evaluator(h)
    eq(ev.common.cutoff_ms, tape["cutoff_ms"])
    eq(ev.env.base[ev.children], tape["fees"])
    eq(ev.env.gas[ev.children], tape["gas"])
    eq(ev.common.day.value_counts().sort_index(), [5353, 6575])
    valid = data.load("validation")["origins"]
    assert len(valid) == 1188 and valid[-1] + 5 < h[0] - 20
    plans = {}
    records = {r["key"]: r for r in read(OUT / "training.json")}
    steps = {}
    for rule in rules:
        seed = rule["seed"]
        assert (rule["left"], rule["right"], rule["method"]) == (
            key("low", seed),
            key("two", seed),
            "bracket",
        )
        mix = 0
        for k in COMP:
            name = key(k, seed)
            val = ep(k, "instant", "validation", seed)
            eq(val.origin, valid)
            close(val.inclusion.mean(), rule["target"] if k == "A" else rule["available"][name])
            if k != "A":
                mix += weights[k] * val.inclusion.mean()
            m, tips = menu(LEVEL[k])
            f = ep(k, "instant", seed=seed)
            eq(f.origin, h)
            eq(f.cutoff_ms, tape["cutoff_ms"])
            eq(f.M_wei, m)
            q = f[cols("q")].to_numpy()
            assert np.isin(q, tips).all() and (np.diff(q) >= 0).all() and (q == q[:1]).all()
            eq(plans.setdefault(k, q), q)
            if k == "A":
                eq(q, np.load(OUT / "parity_test.npz")["a"])
            else:
                ck = torch.load(OUT / f"checkpoints/{name}.pt", weights_only=True)
                eq(ck["identity"]["tips"], tips)
                steps[name] = ck["best"]["step"]
                assert steps[name] == records[name]["step"]
                net = Policy(len(tips)).eval()
                net.load_state_dict(ck["best"]["net"])
                with torch.no_grad():
                    for start in range(0, N, 1024):
                        ix = slice(start, start + 1024)
                        logits, _ = train.forward(net, None, "B", tape, ix)
                        eq(paths(logits, tips), q[ix])
        close(mix, rule["target"])
    meta = dict(
        weights=weights,
        steps=steps,
        validation=rules,
        anchor=ANCHOR,
        grid={
            k: dict(
                M_wei=menu(LEVEL[k])[0], menu=menu(LEVEL[k])[1].tolist(), plan=plans[k][0].tolist()
            )
            for k in COMP
        },
    )
    return tape, ev, plans, meta


def visibility(q, sc):
    prev = np.column_stack([np.full(len(q), -1), q[:, :-1]])
    bump = (prev >= 0) & (q > prev)
    post = np.maximum.accumulate(bump, axis=1)
    version = 1 + bump.cumsum(axis=1)
    lag = bump & (sc == "delay_1")
    return prev, bump, post, np.where(lag, prev, q), version, version - lag


def flow(p):
    assert np.all((0 <= p) & (p <= 1))
    live = np.cumprod(1 - p, axis=1)
    reach = np.column_stack((np.ones(len(p)), live[:, :-1]))
    hit = reach * p
    close(hit.sum(1) + live[:, -1], 1)
    return reach, hit


def accounts(hit, base, q):
    b = hit * base / 1e9
    tip = hit * q / 1e9
    return np.column_stack([a.sum(1) for a in (hit, b, tip, hit * T)])


def stats(a):
    i, b, t, steps = np.moveaxis(a, -1, 0)
    assert np.all(i > 0)
    return dict(
        inclusion=i,
        paid=b + t,
        base_paid=b,
        priority_paid=t,
        paid_if_included=(b + t) / i,
        base_if_included=b / i,
        tip_if_included=t / i,
        blocks_if_included=steps / i,
    )


def mix(a, w):
    return w["low"] * a["low"] + w["two"] * a["two"]


def service(di, dl):
    if abs(di) > CFG["inclusion_tolerance"]:
        return "non comparabile"
    if abs(dl) > CFG["wait_tolerance"]:
        return "latenza fuori soglia"
    return "parità formale"


def replicate(tape, ev, plans, w):
    ref = pd.read_csv(OUT / "appaiati.csv").query(
        "kind=='matched' and policy=='B' and comparator=='A'"
    )
    rows = []
    for sc in SCENARIOS:
        raw = {}
        for k, q in plans.items():
            f = ep(k, sc)
            eq(f.origin, tape["origins"])
            eq(f.cutoff_ms, tape["cutoff_ms"])
            eq(f[cols("q")], q)
            _, _, post, v, _, _ = visibility(q, sc)
            eq(v, f[cols("visible")])
            p, s = ev.env.hazards(tape["origins"], v)
            close(p, f[cols("p")])
            eq(s & ~post, f[cols("support")])
            reach, hit = flow(p)
            close(hit, f[cols("inc")])
            close((reach * ~(s & ~post)).sum(1), f.unsupported_attempt_mass)
            a = accounts(hit, tape["fees"], v)
            close(a, f[["inclusion", "base_paid", "priority_paid", "mass_steps"]])
            close(a[:, 1] + a[:, 2] + (1 - a[:, 0]) * menu(LEVEL[k])[0] / 1e9, f.objective)
            raw[k] = a.mean(0)
            if k != "A":
                r = ep(k, sc, seed=44)
                eq(r.origin, f.origin)
                eq(
                    r[cols("q") + cols("visible") + cols("p")],
                    f[cols("q") + cols("visible") + cols("p")],
                )
        b = stats(mix(raw, w))
        a = stats(raw["A"])
        for name in b:
            sel = ref[(ref.scenario == sc) & (ref.metric == name)]
            assert len(sel) == 2
            close(sel.left, b[name])
            close(sel.right, a[name])
        saving = 100 * (1 - b["paid_if_included"] / a["paid_if_included"])
        assert round(saving, 2) == (6.87 if sc == "instant" else 5.94)
        print("Replica history", sc, round(saving, 6), "%", flush=True)
        for side, values in (("A", a), ("B", b)):
            rows.append(dict(scenario=sc, policy=side, **values))
    return pd.DataFrame(rows)


def batch(h, gas, plans, env):
    result = {"origins": h}
    feasible = gas >= bellman.L
    curve = kernel.curve()
    for sc in SCENARIOS:
        for k, q in plans.items():
            _, _, post, v, _, _ = visibility(q, sc)
            hist, sh = env["history"].hazards(h, v)
            old, so = env["original"].hazards(h, v)
            log = bellman.inclusion(v, 0, 0, 0, curve) * feasible
            for name, value in dict(
                history=hist,
                priority_log=log,
                original=old,
                history_gas=hist * feasible,
                strict=sh & ~post,
                old_strict=so & ~post & feasible,
                original_native=so,
            ).items():
                result[f"{sc}_{k}_{name}"] = value
    return result


def pilot(tape, plans, env):
    s = slice(0, 256)
    t0 = time.perf_counter()
    a = batch(tape["origins"][s], tape["gas"][s], {k: q[s] for k, q in plans.items()}, env)
    for p in a.values():
        if p.dtype.kind == "f":
            flow(p)
    seconds = time.perf_counter() - t0
    print("Pilot 256, secondi", seconds, flush=True)
    return a, seconds


def version_checks(out, origins, plans):
    """Audit the prescribed action, separate from the version visible under delay."""
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from experiments.math_exp.control_exp.version_validation import support as s

    root = Path("outputs/control_exp")
    paths = [
        root / name
        for name in (
            "end_to_end/cohort/blocks.parquet",
            "e2e_validation/survival/selection.json",
            "version_validation/support/factual_slots.parquet",
            "execution_audit/factual_raises.csv",
            "execution_audit/other_wide.csv",
        )
    ]
    blocks = pd.read_parquet(
        paths[0], columns=["parent_height", "cutoff_ms", "x", "base_wei"]
    ).set_index("parent_height")
    median = json.loads(paths[1].read_text())["train_median"]
    facts = pd.read_parquet(paths[2], filters=[("day", "<=", "2026-07-19")])
    assert facts.day.ge("2026-07-06").all() and not facts.lag_sensitivity_only.any()
    pairs = pd.read_csv(paths[3]).assign(action="raise")
    pairs["active_slot"] = pairs.slot
    raised = facts[facts.action.eq("raise")]
    link = ["group", "parent_height", *s.EXACT, "age_ms"]
    check = pairs.merge(raised, on=link, validate="one_to_one")
    assert len(raised) == len(check) == len(pairs) == 19 and pairs.group.nunique() == 18
    assert (
        check.outcome1_strict.eq(check.outcome).all() and check.outcome1.eq(check.weak_label).all()
    )
    pairs["prev_cutoff_ms"] = (pairs.parent_height - 1).map(blocks.cutoff_ms)
    assert pairs.cutoff_ms.eq(pairs.parent_height.map(blocks.cutoff_ms)).all()
    assert (
        pairs.prev_seen_ms.le(pairs.prev_cutoff_ms).all()
        and pairs.new_seen_ms.gt(pairs.prev_cutoff_ms).all()
    )
    assert (
        pairs.new_seen_ms.le(pairs.cutoff_ms).all()
        and pairs.eligible.all()
        and pairs.wide_cap.all()
    )
    assert (
        pairs.winner_height.gt(pairs.parent_height).all() and pairs.q_wei.gt(pairs.prev_q_wei).all()
    )
    assert pairs[["prev_cap_wei", "fee_cap"]].notna().all().all()
    verified = pairs[pairs.outcome1_strict.ne("unknown")]
    assert len(verified) == 1 and verified.winner_basis.isin(["roster", "receipt"]).all()
    assert (
        verified.winner_height.eq(verified.parent_height + 1).all()
        and verified.winner_hash.eq(verified.tx_hash).all()
    )
    pairs["resident_at_node"] = pairs["node_accepted"] = pairs["builder_timing"] = "unknown"
    pairs["verified_version_next"] = np.where(
        pairs.outcome1_strict.eq("new"), pairs.tx_hash, "unknown"
    )
    pairs.to_csv(out / "donatori_rialzi.csv", index=False)

    cells = []
    for arm, key in {"A": "A__M4__13__0", "low": "B__low__13__43", "two": "B__two__13__43"}.items():
        plan = plans[arm]
        assert (
            plan.shape == (len(origins), 5)
            and (plan >= 0).all()
            and (np.diff(plan, axis=1) >= 0).all()
        )
        reach = {}
        for mode in ("instant", "delay_1"):
            path = root / "joint_economic/episodes/test" / f"{key}__{mode}.parquet"
            paths.append(path)
            row = pd.read_parquet(path).set_index("origin")
            assert row.index.is_unique
            row = row.loc[origins]
            np.testing.assert_array_equal(row[[f"q_{i}" for i in range(1, 6)]], plan)
            p = row[[f"p_{i}" for i in range(1, 5)]].to_numpy()
            reach["history_" + mode] = np.column_stack(
                [np.ones(len(origins)), np.cumprod(1 - p, axis=1)]
            )
        # All three archived plans start at slot one. Post-holds retain the previous distinct bid.
        old = np.full(len(origins), -1)
        for j in range(5):
            q = plan[:, j]
            bump = q > plan[:, j - 1] if j else np.zeros(len(origins), bool)
            nv = 1 + np.count_nonzero(np.diff(plan[:, : j + 1], axis=1), axis=1)
            old = np.where(bump, plan[:, j - 1], old)
            action = np.select(
                [bump, nv > 1], ["raise", "post_hold"], default="hold" if j else "fresh"
            )
            h = origins + j
            rows = pd.DataFrame(
                dict(
                    arm=arm,
                    action=action,
                    active_slot=j + 1,
                    visible_versions=nv,
                    wide_cap=True,
                    prev_q_wei=np.where((nv == 1) & (j > 0), q, old),
                    q_wei=q,
                    parent_height=h,
                    age_ms=blocks.loc[h, "cutoff_ms"].to_numpy()
                    - blocks.loc[origins, "cutoff_ms"].to_numpy(),
                    **{k: v[:, j] for k, v in reach.items()},
                )
            )
            cells.append(s.covariates(rows, blocks, median))
    keys = list(dict.fromkeys(["arm", *s.EXACT, *s.NEAR]))
    cells = (
        pd.concat(cells)
        .groupby(keys, as_index=False)
        .agg(
            paths=("parent_height", "size"),
            min_age_ms=("age_ms", "min"),
            max_age_ms=("age_ms", "max"),
            history_instant=("history_instant", "sum"),
            history_delay_1=("history_delay_1", "sum"),
        )
    )
    assert cells.groupby("arm").paths.sum().eq(len(origins) * 5).all()
    # Additional delayed first sighting allowed only as a check on the first raise at step 2.
    lag = pd.read_csv(paths[4]).query("lag_only").assign(action="raise", active_slot=2)
    assert len(lag) == 1 and lag.slot.eq(2).all()
    relaxed = s.covariates(lag, blocks, median)
    tables = []
    for through in ("2026-07-18", "2026-07-19"):
        table = cells.assign(through=through)
        donors = facts[facts.day.le(through)]
        for level, fields in [("exact", s.EXACT), ("near", s.NEAR)]:
            counts = s.fit_cells(donors, level, through)
            span = (
                donors.drop_duplicates([level, "group"])
                .groupby(level)
                .agg(
                    all_parents=("parent_height", "nunique"),
                    min_tip=("q_wei", "min"),
                    max_tip=("q_wei", "max"),
                    min_age=("age_ms", "min"),
                    max_age=("age_ms", "max"),
                )
            )
            counts = counts.join(span)
            lookup = (
                donors[[*fields, level]]
                .drop_duplicates()
                .join(counts, on=level)
                .drop(columns=level)
            )
            assert not lookup.duplicated(fields).any()
            table = table.merge(
                lookup.rename(columns={c: level + "_" + c for c in counts}),
                how="left",
                on=fields,
                validate="many_to_one",
            )
            for c in counts:
                col = level + "_" + c
                if c == "supported":
                    table[col] = table[col].eq(True)
                elif c.startswith(("min_", "max_")):
                    table[col] = table[col].astype("Int64")
                else:
                    table[col] = table[col].fillna(0).astype(int)
            assert table.loc[table.visible_versions.gt(1), level + "_n"].eq(0).all()
            assert not table[level + "_supported"].any()
            assert table[fields].merge(relaxed[fields], on=fields).empty
        tables.append(table)
    pd.concat(tables).to_csv(out / "celle_versioni.csv", index=False)
    return paths


def donors(out, plans, env):
    # Rebuild the relevant at-risk cells, without estimating any curve.
    used = np.unique(np.stack(list(plans.values())))
    assert used.min() == 3191935
    land = pd.read_parquet(survival.LANDMARKS)
    assert land.day.between("2026-07-06", "2026-07-21").all()
    land = land[land.wide_cap & land.common_economic_origin]
    hist = env["history"]
    fresh = land[(land.population == "fresh") & (land.prior_alternatives == 0)].copy()
    fresh["b"] = hist.base[fresh.parent_height.to_numpy() - hist.first] >= hist.median
    fresh["x"] = hist.full[fresh.parent_height.to_numpy() - hist.first] >= 1
    fresh["band"] = p50.band(fresh.q_wei)
    train_f = fresh[fresh.split == "train"]
    assert train_f.age_ms.eq(0).all() and train_f.lag_ms.between(1, 1000).all()
    p50.history()  # independent full reconstruction of counts against original surface
    obs = pd.read_parquet(BASE / "end_to_end/execution/observed_one_step.parquet")
    assert obs.day.between("2026-07-06", "2026-07-21").all()
    old = env["original"]
    fit = obs[obs.split == "train"].copy()
    h = fit.parent_height.to_numpy() - old.first
    fit["gas"] = old.gas[h + 1]
    fit["a"], fit["b"], fit["x"], fit["band"] = execution._indices(
        fit.age_ms, fit.q_wei, old.base[h], old.full[h + 1], old.median
    )
    fit = fit[fit.gas >= 21000]
    surface = pd.read_parquet(BASE / "end_to_end/execution/hazard_surface.parquet").set_index(
        ["a", "b", "x", "q"]
    )
    log = obs[(obs.day == "2026-07-19") & (obs.parent_height <= 25568139)].copy()
    log["band"] = p50.band(log.q_wei)
    assert len(log) == 728
    z = np.log1p(log.q_wei)
    close([z.mean(), z.std(ddof=0)], [*kernel.curve()["center"], *kernel.curve()["scale"]])
    bands = p50.internal().query("role=='train'").reset_index(drop=True)
    records = []

    def add(model, g, q, band, ref, **meta):
        exact = g[g.q_wei == q]
        facts = dict(
            n=len(g),
            groups=g.group.nunique(),
            parents=g.parent_height.nunique(),
            events=int(g.y.sum()),
            age_min=g.age_ms.min(),
            age_max=g.age_ms.max(),
            q_min=g.q_wei.min(),
            q_max=g.q_wei.max(),
        )
        for field in ("n", "groups", "parents", "events"):
            assert facts[field] == ref[field]
        if len(g) and model != "priority_log":
            for field in ("age_min", "age_max", "q_min", "q_max"):
                assert facts[field] == ref[field]
        records.append(
            dict(
                model=model,
                q_wei=q,
                band=p50.BANDS[band],
                **meta,
                **facts,
                base_min=ref.get("base_min"),
                base_max=ref.get("base_max"),
                exact_groups=exact.group.nunique(),
                exact_parents=exact.parent_height.nunique(),
                exact_events=int(exact.y.sum()),
            )
        )

    for q in used:
        band = int(p50.band(q))
        ref = bands.iloc[band]
        add(
            "priority_log",
            log[log.band == band],
            q,
            band,
            dict(n=ref.rows, groups=ref.groups, parents=ref.parents, events=ref.included),
            p=bellman.inclusion(q, 0, 0, 0, kernel.curve()),
        )
        for b in (0, 1):
            for x in (0, 1):
                fs = train_f[(train_f.b == b) & (train_f.x == x) & (train_f.band == band)]
                for j in T:
                    g = fs[fs.known_through >= j]
                    index = (j - 1, 0, band, 0, b, x)
                    ref = {name: arr[index] for name, arr in hist.surface.items()}
                    add(
                        "history",
                        g.assign(y=g.event_step == j),
                        q,
                        band,
                        ref,
                        step=j,
                        b=b,
                        x=x,
                        p=ref["history"],
                    )
                osub = fit[(fit.b == b) & (fit.x == x) & (fit.band == band)]
                for age in range(5):
                    ref = surface.loc[age, b, x, band].to_dict()
                    ref["events"] = ref["yes"]
                    add(
                        "original",
                        osub[osub.a == age],
                        q,
                        band,
                        ref,
                        age_bin=age,
                        b=b,
                        x=x,
                        p=ref["p"],
                    )
    pd.DataFrame(records).to_csv(out / "celle_offerte.csv", index=False)
    test = land[land.split == "test"]
    return {
        pop: pd.MultiIndex.from_frame(g[["parent_height", "q_wei"]]).unique()
        for pop, g in test.groupby("population")
    }


def checkpoint(out, tape, plans, env, pilot_data):
    # A different replay implementation or frozen surface invalidates the batch cache.
    stamp = hashlib.sha256(
        (
            ANCHOR
            + inspect.getsource(batch)
            + inspect.getsource(visibility)
            + sha(execution.__file__)
            + sha(execution.OUT / "configuration.json")
            + sha(execution.OUT / "hazard_surface.parquet")
        ).encode()
    ).hexdigest()
    folder = out / "batch"
    folder.mkdir(exist_ok=True)
    pieces = []
    for j in range(0, N, 2048):
        ix = slice(j, j + 2048)
        f = folder / f"{j:05}.npz"
        receipt = f.with_suffix(".json")
        if not (
            receipt.exists() and f.exists() and read(receipt) == dict(stamp=stamp, sha256=sha(f))
        ):
            a = batch(
                tape["origins"][ix], tape["gas"][ix], {k: q[ix] for k, q in plans.items()}, env
            )
            with f.with_suffix(".part").open("wb") as stream:
                np.savez_compressed(stream, **a)
            f.with_suffix(".part").replace(f)
            save(receipt, dict(stamp=stamp, sha256=sha(f)))
        with np.load(f) as z:
            eq(z["origins"], tape["origins"][ix])
            pieces.append(dict(z))
    all_p = {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
    for key, v in pilot_data.items():
        eq(all_p[key][: len(v)], v)
    return all_p


def diagnostic(tape, plans, env, exact):
    h = tape["origins"]
    e = env["history"]
    result = {}
    for sc in SCENARIOS:
        for k, q in plans.items():
            prev, bump, post, v, version, race = visibility(q, sc)
            action = np.select(
                [prev < 0, bump, post], ["invio", "rialzo", "mantiene_post"], default="mantiene"
            )
            parent = h[:, None] + T - 1
            cutoff = e.time[parent - e.first]
            matches = np.zeros_like(bump)
            for i in range(5):
                keys = pd.MultiIndex.from_arrays([parent[:, i], v[:, i]])
                matches[:, i] = keys.isin(exact["pending" if i else "fresh"])
            result[sc, k] = dict(
                parent=parent,
                cutoff_ms=cutoff,
                child=parent + 1,
                action=action,
                prev_q=prev,
                decided_q=q,
                visible_q=v,
                submitted_version=version,
                racing_version=race,
                age_ms=cutoff - cutoff[:, :1],
                same_parent_price=matches,
                base_wei=tape["fees"],
                gas_ok=tape["gas"] >= 21000,
            )
            eq(matches[:, 0].sum(), 157 if k == "A" else 0)
            assert np.all(v > 1000000)
    return result


def trace(out, tape, diagnostics, cache, w):
    # One row per surviving plan position. All models see exactly the same version.
    parts = []
    for (sc, k), d in diagnostics.items():
        f = pd.DataFrame({name: arr.ravel() for name, arr in d.items()})
        f["origin"] = np.repeat(tape["origins"], 5)
        f["slot"] = np.tile(T, N)
        f["component"] = k
        f["weight"] = w[k]
        f["scenario"] = sc
        f["M_wei"] = menu(LEVEL[k])[0]
        for name in ("strict", "old_strict", "original_native"):
            f[name] = cache[f"{sc}_{k}_{name}"].ravel()
        for model in MODELS:
            p = cache[f"{sc}_{k}_{model}"]
            r, i = flow(p)
            f[model + "_p"] = p.ravel()
            f[model + "_reach"] = r.ravel()
            f[model + "_hit"] = i.ravel()
            f[model + "_base"] = f.base_wei * i.ravel() / 1e9
            f[model + "_tip"] = f.visible_q * i.ravel() / 1e9
        parts.append(f)
    frame = pd.concat(parts, ignore_index=True)
    assert (
        len(frame) == N * 30
        and not frame.duplicated(["scenario", "component", "origin", "slot"]).any()
    )
    assert not frame.isna().any().any()
    frame.to_parquet(out / "tracce.parquet", compression="zstd", index=False)


def paired(arr, tape, meta, tables):
    stamp = tape["cutoff_ms"]
    width = CFG["bootstrap"]["hours"] * 3600000
    buckets, idx = np.unique(stamp // width * width, return_inverse=True)
    days, w, _ = analysis.draws(buckets, CFG)
    assert len(buckets) == 14 and len(days) == 2 and len(w) == 5003
    labels = [
        "tutto",
        *days,
        *pd.to_datetime(buckets, unit="ms", utc=True).strftime("%Y-%m-%d %H:%M"),
    ]
    w = np.vstack((w, np.eye(len(buckets))))
    n = w @ np.bincount(idx)
    values = {}
    for side, x in arr.items():
        total = np.column_stack([np.bincount(idx, weights=col) for col in x.T])
        values[side] = stats((w @ total) / n[:, None])
    a, b = values["A"], values["B"]
    for field in a:
        delta = b[field] - a[field]
        lo, hi = np.quantile(delta[3:5003], [0.025, 0.975])
        tables["appaiati"].append(
            dict(
                **meta,
                metric=field,
                A=a[field][0],
                B=b[field][0],
                delta=delta[0],
                lower=lo,
                upper=hi,
            )
        )
    for j, label in zip([0, 1, 2, *range(5003, len(w))], labels, strict=True):
        row = dict(**meta, period=label, n=round(n[j]))
        for field in a:
            row["A_" + field] = a[field][j]
            row["B_" + field] = b[field][j]
            row["delta_" + field] = b[field][j] - a[field][j]
        row["service"] = service(row["delta_inclusion"], row["delta_blocks_if_included"])
        row["fee_reduction_pct"] = -100 * row["delta_paid_if_included"] / row["A_paid_if_included"]
        tables["periodi"].append(row)
        if j == 0:
            tables["confronti"].append(row)


def decomposition(sides, meta, tables):
    # Symmetric shift in conditional prices and in normalized origin weights.
    a, b = sides["A"], sides["B"]
    prob_a = a[:, 0] / a[:, 0].sum()
    prob_b = b[:, 0] / b[:, 0].sum()
    assert min(prob_a.min(), prob_b.min()) > 0
    for field, col in [("base", 1), ("tip", 2), ("fee", None)]:

        def cost(side, c=col):
            amount = side[:, c] if c else side[:, 1] + side[:, 2]
            return amount / side[:, 0]

        ca, cb = cost(a), cost(b)
        within = np.sum(0.5 * (prob_a + prob_b) * (cb - ca))
        composition = np.sum(0.5 * (cb + ca) * (prob_b - prob_a))
        delta = np.sum(prob_b * cb - prob_a * ca)
        close(within + composition, delta)
        tables["composizione"].append(
            dict(
                **meta,
                field=field,
                within=within,
                composition=composition,
                delta=delta,
                origin_weight_tv=abs(prob_b - prob_a).sum() / 2,
            )
        )


def attribute(d, sc, model, hits, reach, cache, weights, tables):
    a = hits["A"]
    den_a = a.sum()
    den_b = mix(hits, weights).sum()
    for k in ("low", "two"):
        da, db = d[sc, "A"], d[sc, k]
        b = hits[k]
        weak = ~(cache[f"{sc}_A_strict"] & cache[f"{sc}_{k}_strict"])
        assert not cache[f"{sc}_A_old_strict"].any()
        for j in range(5):
            act_a, act_b = da["action"][0, j], db["action"][0, j]
            label = (
                "invio · B più bassa"
                if j == 0
                else ("rialzo" if act_b == "rialzo" else "mantiene")
                + " B / "
                + ("rialzo" if act_a == "rialzo" else "mantiene")
                + " A"
            )
            for bad in (False, True):
                mask = weak[:, j] == bad
                if not mask.any():
                    continue
                row = dict(
                    model=model,
                    scenario=sc,
                    component=k,
                    slot=j + 1,
                    divergence=label,
                    weak_pair=bad,
                    weight=weights[k],
                    origins=int(mask.sum()),
                )
                for side, hit, den, dd, arm in [("A", a, den_a, da, "A"), ("B", b, den_b, db, k)]:
                    mass = hit[mask, j]
                    w = weights[k]
                    base = mass @ dd["base_wei"][mask, j] / 1e9
                    tip = mass @ dd["visible_q"][mask, j] / 1e9
                    row.update(
                        {
                            side + "_" + name: value
                            for name, value in dict(
                                decided=dd["decided_q"][0, j],
                                visible=dd["visible_q"][0, j],
                                attempts=w * reach[arm][mask, j].sum(),
                                hit=w * mass.sum(),
                                base_paid=w * base / N,
                                tip_paid=w * tip / N,
                                base_if_inc=w * base / den,
                                tip_if_inc=w * tip / den,
                                latency=w * mass.sum() * (j + 1) / den,
                                local_fee=(base + tip) / mass.sum() if mass.sum() else np.nan,
                            ).items()
                        }
                    )
                for field in (
                    "base_paid",
                    "tip_paid",
                    "base_if_inc",
                    "tip_if_inc",
                    "latency",
                    "hit",
                ):
                    row["delta_" + field] = row["B_" + field] - row["A_" + field]
                row["delta_inclusion"] = row["delta_hit"] / N
                tables["divergenze"].append(row)
        # Each component defines one complete, fixed divergence history.
        for side, hit, dd in (("A", a, da), ("B", b, db)):
            sums = accounts(hit, dd["base_wei"], dd["visible_q"])
            tables["percorsi"].append(
                dict(
                    model=model,
                    scenario=sc,
                    component=k,
                    policy=side,
                    n=N,
                    weight=weights[k],
                    submit_delta=0,
                    initial_delta=db["decided_q"][0, 0] - da["decided_q"][0, 0],
                    first_raise_B=np.flatnonzero(db["action"][0] == "rialzo")[0] + 1,
                    first_raise_A=np.flatnonzero(da["action"][0] == "rialzo")[0] + 1,
                    **stats(sums.mean(0)),
                )
            )
    for arm in COMP:
        dd = d[sc, arm]
        sh = cache[f"{sc}_{arm}_strict"]
        so = cache[f"{sc}_{arm}_old_strict"]
        for j in range(5):
            rr = reach[arm][:, j] * weights[arm]
            hit = hits[arm][:, j] * weights[arm]
            tables["azioni"].append(
                dict(
                    model=model,
                    scenario=sc,
                    component=arm,
                    policy="A" if arm == "A" else "B",
                    slot=j + 1,
                    action=dd["action"][0, j],
                    decided=dd["decided_q"][0, j],
                    visible=dd["visible_q"][0, j],
                    attempts=rr.sum(),
                    history_supported=rr @ sh[:, j],
                    original_supported=rr @ so[:, j],
                    original_native=rr @ cache[f"{sc}_{arm}_original_native"][:, j],
                    impossible_attempts=rr @ ~dd["gas_ok"][:, j],
                    exact_price_parent=rr @ dd["same_parent_price"][:, j],
                    hit=hit.sum(),
                    hit_weak_history=hit @ ~sh[:, j],
                    hit_no_gas=hit @ ~dd["gas_ok"][:, j],
                    paid=hit @ (dd["base_wei"][:, j] + dd["visible_q"][:, j]) / 1e9 / N,
                    weak_paid=hit
                    @ ((dd["base_wei"][:, j] + dd["visible_q"][:, j]) * ~sh[:, j])
                    / 1e9
                    / N,
                )
            )


def evaluate(out, tape, d, cache, w):
    tables = {
        key: []
        for key in (
            "appaiati",
            "periodi",
            "confronti",
            "composizione",
            "divergenze",
            "percorsi",
            "azioni",
            "penalita",
        )
    }
    reference = pd.read_csv(OUT / "trasporto.csv").query("policy=='B'")
    for sc in SCENARIOS:
        for model in MODELS:
            meta = dict(model=model, scenario=sc)
            reach, hits, raw = {}, {}, {}
            for k in COMP:
                reach[k], hits[k] = flow(cache[f"{sc}_{k}_{model}"])
                raw[k] = accounts(hits[k], tape["fees"], d[sc, k]["visible_q"])
                m = menu(LEVEL[k])[0] / 1e9
                fail = 1 - raw[k][:, 0].mean()
                tables["penalita"].append(
                    dict(
                        **meta,
                        component=k,
                        weight=w[k],
                        M=m,
                        residual=fail,
                        penalty=m * fail,
                        weighted_penalty=w[k] * m * fail,
                    )
                )
            sides = {"A": raw["A"], "B": mix(raw, w)}
            paired(sides, tape, meta, tables)
            line = tables["confronti"][-1]
            alias = {"priority_log": "priority_log_tape", "history_gas": "history_fixed_tape"}.get(
                model, model
            )
            sel = reference[(reference.scenario == sc) & (reference.model == alias)]
            assert len(sel) == 2 and (sel.comparable == (line["service"] == "parità formale")).all()
            for field in ("inclusion", "paid_if_included", "blocks_if_included"):
                close(
                    line["delta_" + field],
                    sel["delta_" + ("wait" if field == "blocks_if_included" else field)],
                )
            decomposition(sides, meta, tables)
            attribute(d, sc, model, hits, reach, cache, w, tables)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
    actions = pd.DataFrame(tables["azioni"])
    actions["kind"] = actions.action.replace({"mantiene_post": "mantiene"})
    keys = ["model", "scenario", "policy"]
    numeric = [
        "attempts",
        "history_supported",
        "original_supported",
        "original_native",
        "impossible_attempts",
        "hit",
        "hit_no_gas",
        "exact_price_parent",
        "hit_weak_history",
        "paid",
        "weak_paid",
    ]
    summary = pd.concat(
        [
            actions.groupby(keys + ["kind"])[numeric].sum().reset_index(),
            actions.groupby(keys)[numeric].sum().reset_index().assign(kind="totale"),
        ]
    )
    for key in ("history_supported", "original_supported", "original_native", "exact_price_parent"):
        summary[key + "_fraction"] = summary[key] / summary.attempts
    summary.to_csv(out / "supporto.csv", index=False)


def bound(p, s, gate, cost, w, maximum):
    # Root of extremal E[(fee-z) I]. A fixed plan, no optimization of bids.
    low = p * s * gate
    high = np.where(s, p, 1.0) * gate
    assert (w * (1 - np.prod(1 - low, axis=2))).sum() > 0
    lo, hi = 0.0, cost.max()
    for _ in range(44):
        z = (lo + hi) / 2
        value = np.zeros(p.shape[:2])
        for j in reversed(range(5)):
            if j == 2 and len(w) == 2:
                # The two B plans have the same visible and decision prefixes until slot 3.
                value = np.broadcast_to((value * w).sum(0), value.shape)
            diff = cost[:, :, j] - z - value
            value = value + diff * np.where((diff > 0) == maximum, high[:, :, j], low[:, :, j])
        if (value * w).sum() > 0:
            lo = z
        else:
            hi = z
    return (lo + hi) / 2


def sensitivity(out, d, cache, w):
    cases = []
    limits = []
    for sc in SCENARIOS:
        bounds = {}
        gate = d[sc, "A"]["gas_ok"]
        for side, arms in [("A", ["A"]), ("B", ["low", "two"])]:
            p = np.stack([cache[f"{sc}_{k}_history"] for k in arms])
            s = np.stack([cache[f"{sc}_{k}_strict"] for k in arms])
            cost = np.stack([(d[sc, k]["base_wei"] + d[sc, k]["visible_q"]) / 1e9 for k in arms])
            weights = np.array([w[k] for k in arms])[:, None]
            ends = [bound(p, s, gate, cost, weights, flag) for flag in (False, True)]
            inc = [
                (weights * (1 - np.prod(1 - np.where(s, p, x) * gate, axis=2))).sum() / N
                for x in (0.0, 1.0)
            ]
            bounds[side] = np.array([*ends, *inc])
        a, b = bounds["A"], bounds["B"]
        bounds["B-A"] = b - a[[1, 0, 3, 2]]
        for side, (lo, hi, imin, imax) in bounds.items():
            limits.append(
                dict(scenario=sc, side=side, fee_min=lo, fee_max=hi, inc_min=imin, inc_max=imax)
            )
        for mode in (
            "0",
            "0.25",
            "0.5",
            "0.75",
            "1",
            "log_weak",
            "original_weak",
            "log_first",
            "log_later",
        ):
            raw = {}
            for k in COMP:
                h = cache[f"{sc}_{k}_history"]
                log = cache[f"{sc}_{k}_priority_log"]
                old = cache[f"{sc}_{k}_original"]
                s = cache[f"{sc}_{k}_strict"]
                if mode == "log_first":
                    p = np.where(T == 1, log, h)
                elif mode == "log_later":
                    p = np.where(T > 1, log, h)
                else:
                    alt = (
                        log
                        if mode == "log_weak"
                        else old
                        if mode == "original_weak"
                        else float(mode)
                    )
                    p = np.where(s, h, alt)
                _, hit = flow(p * gate)
                dd = d[sc, k]
                raw[k] = accounts(hit, dd["base_wei"], dd["visible_q"]).mean(0)
            a, b = stats(raw["A"]), stats(mix(raw, w))
            row = dict(scenario=sc, mode=mode)
            for field in a:
                row["A_" + field], row["B_" + field], row["delta_" + field] = (
                    a[field],
                    b[field],
                    b[field] - a[field],
                )
            row["service"] = service(row["delta_inclusion"], row["delta_blocks_if_included"])
            if mode not in ("log_first", "log_later"):
                lo, hi, imin, imax = bounds["B-A"]
                assert lo - 1e-10 <= row["delta_paid_if_included"] <= hi + 1e-10
                assert imin - 1e-10 <= row["delta_inclusion"] <= imax + 1e-10
            cases.append(row)
    pd.DataFrame(cases).to_csv(out / "sensibilita.csv", index=False)
    pd.DataFrame(limits).to_csv(out / "limiti.csv", index=False)


def reconcile(out):
    def csv(name):
        return pd.read_csv(out / f"{name}.csv")

    frame = pd.read_parquet(out / "tracce.parquet")
    ref = pd.read_csv(OUT / "appaiati.csv").query("kind=='matched' and policy=='B' and seed==43")
    app = csv("appaiati")
    verify = app.query("model=='history'").merge(
        ref, on=["metric", "scenario"], suffixes=("", "_ref")
    )
    assert len(verify) == 16
    for new, old in [("A", "right"), ("B", "left"), ("lower", "lower_ref"), ("upper", "upper_ref")]:
        close(verify[new], verify[old])
    summary = csv("confronti")
    daily = csv("periodi")
    div = csv("divergenze")
    support = csv("supporto")
    checks = []
    for r in summary.itertuples():

        def select(df, current=r):
            return df[(df.model == current.model) & (df.scenario == current.scenario)]

        period = select(daily)
        assert len(period) == 17 and period.n.iloc[3:].sum() == period.n.iloc[1:3].sum() == N
        sub = select(div)
        bad = sub[sub.weak_pair]
        for side in ("A", "B"):
            g = frame[(frame.scenario == r.scenario) & (frame.component.eq("A") == (side == "A"))]
            # Independent integration from conditional probabilities on disk.
            p = g[r.model + "_p"].to_numpy().reshape(-1, 5)
            live = np.cumprod(1 - p, axis=1)
            hit = -np.diff(live, prepend=1.0, axis=1).ravel()
            close(hit, g[r.model + "_hit"])
            v = hit * g.weight.to_numpy()
            eq(g.racing_version <= g.submitted_version, True)
            close(v.sum() / N, getattr(r, side + "_inclusion"))
            close(v @ g.slot / v.sum(), getattr(r, side + "_blocks_if_included"))
            paid = v @ (g.base_wei + g.visible_q) / 1e9
            close(paid / N, getattr(r, side + "_paid"))
            close(paid / v.sum(), getattr(r, side + "_paid_if_included"))
            close(sub[side + "_hit"].sum() / N, v.sum() / N)
            s = select(support)
            s = s[s.policy == side]
            total = s[s.kind == "totale"].iloc[0]
            assert len(s) == 4 and (s.history_supported <= s.attempts + 1e-8).all()
            close(total.paid, paid / N)
            close(total.hit / N, v.sum() / N)
            for col in ("hit", "attempts", "history_supported", "original_supported"):
                close(s.loc[s.kind != "totale", col].sum() / N, total[col] / N)
        for label, target in [
            ("base_if_inc", "base_if_included"),
            ("tip_if_inc", "tip_if_included"),
            ("base_paid", "base_paid"),
            ("tip_paid", "priority_paid"),
            ("inclusion", "inclusion"),
            ("latency", "blocks_if_included"),
        ]:
            close(sub["delta_" + label].sum(), getattr(r, "delta_" + target))
        diff = (bad.delta_base_if_inc + bad.delta_tip_if_inc).sum()
        checks.append(
            dict(
                model=r.model,
                scenario=r.scenario,
                delta_fee=r.delta_paid_if_included,
                weak_delta=diff,
                weak_fraction=diff / r.delta_paid_if_included,
                paired_supported_delta=r.delta_paid_if_included - diff,
                comparable_days=int(period.service.iloc[1:3].eq("parità formale").sum()),
                comparable_clusters=int(period.service.iloc[3:].eq("parità formale").sum()),
            )
        )
    pd.DataFrame(checks).to_csv(out / "riconciliazione.csv", index=False)
    # Pool paired slot contributions on the original denominator. Local prices use only
    # hit mass within a category, and must never be added across categories.
    groups = []
    for (model, sc, label), g in div.groupby(["model", "scenario", "divergence"]):
        row = dict(model=model, scenario=sc, divergence=label)
        for side in ("A", "B"):
            mass = g[side + "_hit"].sum()
            base = g[side + "_base_paid"].sum()
            tip = g[side + "_tip_paid"].sum()
            inc = summary.loc[
                (summary.model == model) & (summary.scenario == sc), side + "_inclusion"
            ].item()
            row.update(
                {
                    side + "_" + key: value
                    for key, value in dict(
                        attempts=g[side + "_attempts"].sum(),
                        hit=mass,
                        inclusion_contribution=mass / N,
                        paid=base + tip,
                        base_paid=base,
                        tip_paid=tip,
                        local_fee=(base + tip) * N / mass,
                        local_base=base * N / mass,
                        local_tip=tip * N / mass,
                        local_wait=(g[side + "_hit"] @ g.slot) / mass,
                        fee_contribution=(base + tip) / inc,
                    ).items()
                }
            )
        for field in ("delta_base_if_inc", "delta_tip_if_inc", "delta_inclusion", "delta_latency"):
            row[field] = g[field].sum()
        close(
            row["B_fee_contribution"] - row["A_fee_contribution"],
            row["delta_base_if_inc"] + row["delta_tip_if_inc"],
        )
        groups.append(row)
    pd.DataFrame(groups).to_csv(out / "gruppi.csv", index=False)


def plots(out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter
    from PIL import Image

    ink, teal, blue, rust, grey = "#172F45", "#00796E", "#3465A4", "#BC4E2F", "#586976"
    plt.rcParams.update(
        {
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": grey,
            "ytick.color": ink,
            "font.size": 11,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#CCD5DB",
            "axes.titleweight": "bold",
            "axes.titlecolor": ink,
            "axes.titlepad": 12,
            "axes.axisbelow": True,
        }
    )

    def dec(x, digits=2):
        return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")

    def finish(fig, name, title, subtitle, note, handles):
        fig.text(0.045, 0.94, title, fontsize=19, weight="bold")
        fig.text(0.045, 0.883, subtitle, fontsize=11.5, color=grey)
        fig.legend(
            handles=handles, loc="lower left", bbox_to_anchor=(0.036, 0.022), ncol=4, frameon=False
        )
        fig.text(0.045, 0.105, note, fontsize=10, color=grey)
        fig.savefig(out / name, dpi=155, facecolor="white")
        plt.close(fig)
        with Image.open(out / name) as img:
            assert img.width > 1600 and img.height > 750
            img.verify()

    summaries = pd.read_csv(out / "confronti.csv")
    models = ["history", "original", "priority_log"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.3), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.965, wspace=0.14, bottom=0.255, top=0.75)
    for ax, model in zip(axes, models, strict=True):
        ax.set_title(model, loc="left", fontsize=14)
        ax.set_ylim(0.128, 0.155)
        ax.set_xlim(94.25, 99.85)
        ax.set_xticks(range(95, 100))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _pos: dec(x, 3)))
        ax.grid(color="#e4eaee")
        for r in summaries[summaries.model == model].itertuples():
            y = [r.A_paid_if_included, r.B_paid_if_included]
            x = [r.A_inclusion * 100, r.B_inclusion * 100]
            ok = r.service == "parità formale"
            marker = "o" if r.scenario == "instant" else "s"
            ax.plot(x, y, color=grey if ok else rust, ls="-" if ok else "--", lw=1.8)
            ax.scatter(x, y, marker=marker, c=[blue, teal], s=90, zorder=3)
            offset = 11 if r.scenario == "instant" else -11
            ax.annotate(
                dec(r.delta_inclusion * 100, 3),
                xy=(np.mean(x), np.mean(y)),
                xytext=(offset, 0),
                textcoords="offset points",
                va="center",
                ha="left" if offset > 0 else "right",
                color=ink if ok else rust,
                fontsize=10,
                weight="bold",
            )
        ax.set_xlabel("Inclusione H5 (%)", labelpad=9)
    axes[0].set_ylabel("Fee per incluso (gwei/gas)", labelpad=9)
    finish(
        fig,
        "frontiera.png",
        "Costo e inclusione dei piani congelati",
        "Ogni segmento unisce Bellman e la miscela B nello stesso scenario. Le "
        "etichette riportano Δ inclusione B − A in punti percentuali.",
        "I tratti rossi indicano servizio fuori tolleranza. I segmenti collegano "
        "confronti discreti, senza interpolare nuove politiche.",
        [
            Line2D([], [], marker=m, color=c, ms=8, ls="", label=lbl)
            for m, c, lbl in [
                ("o", blue, "A · Bellman"),
                ("o", teal, "B · miscela"),
                ("o", grey, "Immediato"),
                ("s", grey, "Ritardo di un blocco"),
            ]
        ],
    )
    g = pd.read_csv(out / "gruppi.csv").query("model=='history'")
    order = [
        "invio · B più bassa",
        "mantiene B / rialzo A",
        "mantiene B / mantiene A",
        "rialzo B / rialzo A",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True)
    fig.subplots_adjust(left=0.192, right=0.966, wspace=0.115, bottom=0.215, top=0.742)
    for ax, sc, label in zip(axes, SCENARIOS, ["Immediato", "Ritardo di un blocco"], strict=True):
        values = g[g.scenario == sc].set_index("divergence").loc[order]
        total = values.delta_base_if_inc.sum() + values.delta_tip_if_inc.sum()
        ax.set_title(label + "    " + dec(total * 1e3, 3), loc="left")
        ax.set_xlim(-6.6, 2.1)
        ax.set_yticks(
            range(4),
            [
                "B offre meno all’invio",
                "B mantiene, A rialza",
                "Entrambe mantengono",
                "Entrambe rialzano",
            ],
        )
        ax.tick_params(axis="y", length=0, pad=12)
        ax.grid(axis="x", color="#e4eaee")
        ax.axvline(0, color=ink, lw=0.8)
        for shift, col, c in [(-0.17, "delta_base_if_inc", blue), (0.17, "delta_tip_if_inc", teal)]:
            v = values[col] * 1e3
            bars = ax.barh(np.arange(4) + shift, v, color=c, height=0.29)
            ax.bar_label(bars, labels=[dec(x, 3) for x in v], padding=4, fontsize=9)
        ax.set_ylim(3.55, -0.55)
    finish(
        fig,
        "divario.png",
        "Da quali decisioni viene la differenza di costo",
        "History  ·  Contributi B − A in millesimi di gwei/gas per incluso. A sinistra "
        "dello zero B spende meno.",
        "Ogni contributo usa la massa inclusa complessiva della propria politica. La "
        "classificazione segue la decisione, il prezzo segue la versione in gara.",
        [Patch(color=blue, label="Base fee"), Patch(color=teal, label="Tip effettiva")],
    )
    support = pd.read_csv(out / "supporto.csv").query("model=='history' and scenario=='instant'")
    checks = (
        pd.read_csv(out / "riconciliazione.csv").query("model=='history'").set_index("scenario")
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.3), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(left=0.175, right=0.955, bottom=0.22, top=0.74, wspace=0.42)
    ax = axes[0]
    ax.set_title("Tentativi con supporto · immediato", loc="left")
    for policy, shift, color in (("A", -0.16, blue), ("B", 0.16, teal)):
        v = (
            100
            * support[support.policy == policy]
            .set_index("kind")
            .loc[["invio", "mantiene", "rialzo", "totale"], "history_supported_fraction"]
        )
        bars = ax.barh(np.arange(4) + shift, v, height=0.26, color=color)
        ax.bar_label(bars, labels=[dec(x) + "%" for x in v], padding=4, fontsize=10)
    ax.set_xlim(0, 122)
    ax.set_yticks(range(4), ["Invii", "Mantenimenti", "Rialzi", "Tutti i tentativi"])
    ax.invert_yaxis()
    ax = axes[1]
    ax.set_title("Quota del divario di fee", loc="left")
    v = 100 * checks.loc[list(SCENARIOS), "weak_fraction"].to_numpy()
    for vals, start, color in [(100 - v, np.zeros(2), grey), (v, 100 - v, rust)]:
        bars = ax.barh(range(2), vals, left=start, height=0.4, color=color)
        ax.bar_label(
            bars,
            labels=[dec(x, 1) + "%" for x in vals],
            label_type="center",
            color="white",
            weight="bold",
        )
    ax.set_yticks(range(2), ["Immediato", "Ritardo 1"])
    ax.set_ylim(1.55, -0.55)
    ax.set_xlim(0, 100)
    for ax in axes:
        ax.tick_params(axis="y", length=0, pad=10)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", color="#e4eaee")
    finish(
        fig,
        "supporto.png",
        "La copertura della fascia non verifica il prezzo esatto",
        "History  ·  A sinistra la quota della massa di tentativi coperta. A destra la "
        "ripartizione del divario netto per incluso.",
        "La coppia è debole se almeno un piano è fuori supporto nello slot. Nessun "
        "rialzo trova un donatore vicino con i criteri per versione.",
        [
            Patch(color=c, label=lbl)
            for c, lbl in [
                (blue, "A · Bellman"),
                (teal, "B · miscela"),
                (grey, "Coppia coperta"),
                (rust, "Coppia debole"),
            ]
        ],
    )


def hashes(out):
    return {
        str(p.relative_to(out)): sha(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "manifest.json" and not p.name.startswith(".")
    }


def run(out):
    import platform
    import resource

    torch.set_num_threads(1)
    start = time.perf_counter()
    tape, ev, plans, meta = lock()
    w = meta["weights"]
    replica = replicate(tape, ev, plans, w)
    env = environments(ev.blocks)
    a, sec = pilot(tape, plans, env)
    out.mkdir(exist_ok=True, parents=True)
    replica.to_csv(out / "replica.csv", index=False)
    extra = version_checks(out, tape["origins"], plans)
    exact = donors(out, plans, env)
    d = diagnostic(tape, plans, env, exact)
    cache = checkpoint(out, tape, plans, env, a)
    trace(out, tape, d, cache, w)
    evaluate(out, tape, d, cache, w)
    sensitivity(out, d, cache, w)
    reconcile(out)
    plots(out)
    src = CODE.parent
    extra.extend(
        [
            CODE,
            src / "version_validation/support.py",
            src / "end_to_end/execution.py",
            src / "p50_audit/support.py",
            execution.OUT / "observed_one_step.parquet",
            BASE / "e2e_validation/histories/manifest.json",
            BASE / "version_validation/support/inventory.csv",
            BASE / "e2e_validation/survival/predictions_test.parquet",
            BASE / "e2e_validation/survival/scores.csv",
            *p50.INPUTS,
            OUT / "manifest.json",
        ]
    )
    extra.extend(
        Path("docs/math_dev") / n
        for n in [
            "math_correction.md",
            "report_economico_congiunto.md",
            "report_rialzi_eseguibili.md",
            "protocollo_supporto_versioni.md",
            "protocollo_economico_congiunto.md",
        ]
    )
    inputs = {str(Path(p).resolve().relative_to(ROOT)): sha(p) for p in extra}
    assert (
        sha(survival.LANDMARKS) == read(BASE / "e2e_validation/histories/manifest.json")["sha256"]
    )
    receipt = dict(
        **meta,
        inputs=inputs,
        products=hashes(out),
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        torch=str(torch.__version__),
        device="cpu",
        clock="seconds, excluding imports",
        pilot_n=256,
        pilot_s=sec,
        batch_n=2048,
        seconds=time.perf_counter() - start,
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        platform=platform.system(),
        n=N,
        dates=["2026-07-20", "2026-07-21"],
        H=5,
        gas=21000,
        models=MODELS,
        scenarios=SCENARIOS,
        bootstrap=CFG["bootstrap"],
        tolerances=[CFG["inclusion_tolerance"], CFG["wait_tolerance"]],
        origin_hash=sha(OUT / "data/test/origins.npy"),
        head=read(OUT / "manifest.json")["head"],
        findings="Segnale condizionato al valutatore. Nessun riscontro canonico comparabile.",
    )
    save(out / "manifest.json", receipt)
    print(
        "Controlli completati",
        len(receipt["products"]),
        "file",
        receipt["seconds"],
        "s",
        flush=True,
    )


def main():
    import argparse
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Ricalcola in una cartella temporanea"
    )
    opt = parser.parse_args()
    manifest = DEST / "manifest.json"
    if not manifest.exists() and not opt.verify:
        run(DEST)
        return
    frozen = read(manifest)
    for p, digest in frozen["inputs"].items():
        if sha(p) != digest:
            raise ValueError(f"Input cambiato: {p}")
    if frozen["products"] != hashes(DEST):
        raise ValueError("File prodotti diversi dal manifest")
    with TemporaryDirectory(prefix="kairos-miscela-") as work:
        run(Path(work))
        new = read(Path(work) / "manifest.json")
        for field in ("weights", "grid", "steps", "origin_hash", "inputs", "products"):
            if new[field] != frozen[field]:
                raise ValueError(f"Verifica fallita per {field}")
    print("Riproduzione indipendente identica, inclusi CSV, tracce, checkpoint e grafici.")


if __name__ == "__main__":
    main()
