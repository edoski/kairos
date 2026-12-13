"""Reprice the frozen July survivor paths, allocating one first inclusion across versions."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..e2e_validation import economics, survival
from ..end_to_end import execution
from ..full_control import replay as historical
from .scenario_metrics import FIELDS, compare, tipping

ROOT = historical.ROOT
CONTROL = ROOT / "outputs/control_exp"
FULL = CONTROL / "full_control"
OUT = CONTROL / "version_validation"
POLICIES = ["base", "rolling_p50", "rise_3_30m", "rise_10_100m", "rise_30_300m"]
SCENARIOS = ["instant", "race", "delay_1", "first_only", "interrupted"]
Q = [f"q_{j}" for j in range(1, 6)]
BASE = [f"base_wei_{j}" for j in range(1, 6)]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def environments(blocks):
    """Use only the already-extracted July BlockFrames for both original surfaces."""
    market = blocks.rename(columns={"base_wei": "base_fee_per_gas"})
    ex = CONTROL / "end_to_end/execution"
    old = execution.ExecutionEnvironment(
        market,
        pd.read_parquet(ex / "hazard_surface.parquet"),
        json.loads((ex / "configuration.json").read_text())["train_base_median_wei"],
    )
    folder = CONTROL / "e2e_validation/survival"
    config = json.loads((folder / "selection.json").read_text())
    if config["selected"] != "history":
        raise ValueError("Frozen execution surface changed")
    hist = survival.SurvivalEnvironment(
        old, pd.read_parquet(folder / "surface.parquet"), config["train_median"], "history"
    )
    return {"original": old, "history": hist}


def competing(born, steps, hazards, scenario):
    """Conditional first-hit probability by publication vintage, oldest to newest.

    born[n, v] is the publication slot, -1 for no version. steps[n, j] is the
    current slot. hazards[n, j, v] is a single-version response under the model.
    """
    born, steps, hazards = map(np.asarray, (born, steps, hazards))
    if (
        born.ndim != 2
        or steps.ndim != 2
        or len(born) != len(steps)
        or hazards.shape != (len(born), steps.shape[1], born.shape[1])
        or not np.isfinite(hazards).all()
        or ((hazards < 0) | (hazards > 1)).any()
    ):
        raise ValueError("Invalid competing-version inputs")
    offered = (born[:, None, :] >= 0) & (born[:, None, :] <= steps[:, :, None])
    first = offered & (offered.cumsum(axis=2) == 1)
    if scenario == "race":
        records = np.maximum.accumulate(np.where(offered, hazards, 0), axis=2)
        return np.diff(records, axis=2, prepend=0)
    if scenario == "instant":
        available = offered
    elif scenario == "delay_1":
        available = offered & (first | (born[:, None, :] < steps[:, :, None]))
    elif scenario == "first_only":
        available = first
    elif scenario == "interrupted":
        available = first & (offered.sum(axis=2, keepdims=True) == 1)
    else:
        raise ValueError(f"Unknown scenario {scenario}")
    latest = available & (available[:, :, ::-1].cumsum(axis=2)[:, :, ::-1] == 1)
    return np.where(latest, hazards, 0)


def hazard_inputs(frame, env):
    plan = frame[Q].to_numpy(dtype="int64")
    prev = np.column_stack((np.full(len(plan), -1), plan[:, :-1]))
    steps = np.broadcast_to(np.arange(5), plan.shape)
    born = np.where((plan >= 0) & (plan != prev), steps, -1)
    single = np.zeros((len(plan), 5, 5))
    for v in range(5):
        held = plan.copy()
        held[:, v + 1 :] = plan[:, v, None]
        single[:, :, v], _ = env.hazards(frame.origin.to_numpy(), held)
    return born, steps, single


def align_support(actions, origins, name, born):
    idx = pd.MultiIndex.from_product([origins, range(1, 6)], names=["origin", "slot"])
    part = actions.loc[actions.policy == name].set_index(["origin", "slot"])
    active = (born >= 0).cumsum(axis=1) > 0
    if not part.index.is_unique or not idx[active.ravel()].isin(part.index).all():
        raise ValueError(f"Missing duplicate-free support decisions for {name}")
    columns = [c for c in part if c == "action" or c.startswith(("near_", "exact_"))]
    part = part[columns].reindex(idx)
    for col in columns:
        if col == "action":
            part[col] = part[col].fillna("wait")
        elif col.endswith("_supported"):
            part[col] = part[col].eq(True)
        else:
            part[col] = part[col].fillna(0)
    return part


def empirical_rates(part, born):
    """Supported two-version cells with unambiguous prices on resolved donors."""
    n = len(born)

    def field(key):
        return part[key].to_numpy().reshape(n, 5)

    known = field("near_known")
    paired = ((born >= 0).cumsum(axis=1) == 2) & np.isin(field("action"), ["raise", "post_hold"])
    observed = (
        field("near_supported").astype(bool)
        & paired
        & (field("near_other") == 0)
        & (field("near_cancel") == 0)
    )
    if (observed & (known <= 0)).any():
        raise AssertionError("Empirical call without donors")
    causes = field("near_old") + field("near_new") + field("near_none")
    if np.any(observed & (causes != known)):
        raise ValueError("Resolved one-slot donor counts do not reconcile")
    denominator = np.where(observed, known, 1)
    old = np.where(observed, field("near_old"), 0) / denominator
    new = np.where(observed, field("near_new"), 0) / denominator
    first = (born >= 0) & ((born >= 0).cumsum(axis=1) == 1)
    second = (born >= 0) & ((born >= 0).cumsum(axis=1) == 2)
    return observed, old[:, :, None] * first[:, None, :] + new[:, :, None] * second[:, None, :]


def account(frame, hazard, born, elapsed):
    plan = frame[Q].to_numpy()
    base = frame[BASE].to_numpy()
    if not np.isfinite(hazard).all() or (hazard < 0).any():
        raise ValueError("Invalid vintage hazard")
    total = hazard.sum(axis=2)
    used = hazard > 0
    if (used & ((born < 0)[:, None, :] | (born[:, None, :] > np.arange(5)[None, :, None]))).any():
        raise ValueError("Included an unavailable version")
    mass, reach = economics.outcome(total)
    by_version = reach[:, :, None] * hazard
    inc = mass.sum(axis=1)
    tail = reach[:, -1] * (1 - total[:, -1])
    if not np.allclose(tail + inc, 1, atol=1e-14, rtol=0) or not np.allclose(
        by_version.sum(axis=2), mass, atol=1e-14, rtol=0
    ):
        raise AssertionError("Absorbing episode does not reconcile")
    fees = np.maximum(plan, 0)[:, None, :]
    base_paid = (base * mass).sum(axis=1) / 1e9
    tip_paid = (fees * by_version).sum(axis=(1, 2)) / 1e9
    result = frame[["origin", "day", "cutoff_ms", "policy"]].copy()
    result["inclusion"] = inc
    result["paid"] = tip_paid + base_paid
    result["mass_steps"] = mass @ np.arange(1, 6)
    result["mass_seconds"] = (mass * elapsed).sum(axis=1)
    result["wait"] = reach.sum(axis=1)
    result["penalty"] = tail * frame.M_wei.to_numpy() / 1e9
    result["objective"] = result.paid + result.penalty
    result["priority_paid"] = tip_paid
    result["base_paid"] = base_paid
    result["terminal_mass"] = tail
    return result, reach, by_version


def archive_panel(stage):
    is_pilot = stage == "pilot"
    split = "validation" if is_pilot else "test"
    origins, common, blocks = historical.load_cohort(split, pilot=is_pilot)
    envs = environments(blocks)
    archive_path = FULL / split / "origins.parquet"
    match = FULL / "validation/matching.json"
    hashes = json.loads((FULL / split / "run.json").read_text())
    if (
        digest(archive_path) != hashes["origins_sha256"]
        or digest(match) != json.loads((FULL / "test/run.json").read_text())["matching_sha256"]
    ):
        raise ValueError("Archived decisions or validation weights changed")
    filters = [("policy", "in", POLICIES), ("evaluator", "in", list(envs))]
    if is_pilot:
        filters.append(("origin", "in", origins.tolist()))
    panel = pd.read_parquet(archive_path, filters=filters)
    rules = [
        r
        for r in json.loads(match.read_text())
        if r["candidate"] == "base" and r["comparator"] == "rise_30_300m"
    ]
    if len(rules) != 1 or rules[0]["method"] != "bracket":
        raise ValueError("Missing or ambiguous validation mixture")
    checked = economics.METRICS + [
        "mass_steps",
        "mass_latency_sec",
        "attempt_mass",
        "unsupported_attempt_mass",
        "replacement_mass",
        "blocks_to_inclusion_or_deadline",
        *Q,
        *BASE,
        *(f"{stem}_{j}" for stem in ["p", "inc", "support"] for j in range(1, 6)),
    ]
    error = 0.0
    m4 = historical.penalty_wei()
    for (model, name), part in panel.groupby(["evaluator", "policy"]):
        part = part.sort_values("origin")
        if not np.array_equal(part.origin, origins) or not np.all(part.M_wei == m4):
            raise ValueError("Unpaired archived episode or inconsistent M")
        bids = part[Q].to_numpy()
        if model == "original":
            history = panel[(panel.evaluator == "history") & (panel.policy == name)].sort_values(
                "origin"
            )
            if not np.array_equal(bids, history[Q].to_numpy()):
                raise ValueError("Different archived actions across evaluators")
        replay = historical.score(envs[model], origins, common, blocks, bids, m4, name)
        diff = abs(replay[checked].to_numpy(float) - part[checked].to_numpy(float)).max()
        if not np.isfinite(diff) or diff > 1e-12:
            raise ValueError(f"Historical benchmark {model}/{name} differs by {diff}")
        error = max(float(diff), error)
    if len(panel) != len(POLICIES) * len(envs) * len(origins):
        raise ValueError("Incomplete archived policy panel")
    audit = dict(
        stage=stage,
        origins=len(origins),
        original_rows_compared=len(panel),
        reproduced_columns=checked,
        max_absolute_error=error,
        M_wei_per_gas=m4,
        weights=rules[0],
        saved_decisions_sha256=digest(archive_path),
        saved_weights_sha256=digest(match),
    )
    return panel.loc[panel.evaluator == "history"], envs["history"], rules[0], audit


def _mixture(frames, rule):
    lo, hi = frames[rule["left"]], frames[rule["right"]]
    if not lo.index.equals(hi.index):
        raise ValueError("Unpaired frozen mixture")
    mixed = lo[["day", "cutoff_ms"]].copy()
    mixed[FIELDS] = (1 - rule["weight"]) * lo[FIELDS] + rule["weight"] * hi[FIELDS]
    return mixed


def support_subset(donors, frame, reach, masses, scenario, name, result):
    """Additive quantities on supported opportunities, conditional on reaching them.

    Donor rates use resolved factual risk sets. Conditional cash in 'model_paid'
    uses the scenario law and the canonical base of the target child.
    """
    base = frame[BASE].to_numpy()[:, :, None]
    offers = np.maximum(frame[Q].to_numpy(), 0)[:, None, :]
    paid = ((base + offers) * masses).sum(axis=2).ravel() / 1e9
    included = masses.sum(axis=2).ravel()
    weight = reach.ravel()
    for level in ["exact", "near"]:
        support = donors[level + "_supported"].to_numpy(dtype=bool)
        for group in ["all", "fresh", "hold", "raise", "post_hold"]:
            mask = support.copy()
            if group != "all":
                mask &= donors.action.eq(group).to_numpy()
            use = donors.loc[mask]
            w = weight[mask]
            counts = {
                k: use[level + "_" + k].to_numpy()
                for k in ["known", "n", "old", "new", "other", "cancel", "none"]
            }
            # Rates describe donors averaged over policy attempt mass; the same
            # donor can be matched to multiple decisions.
            record = dict(
                policy=name,
                definition=level,
                scenario=scenario,
                action=group,
                reached_mass=w.sum(),
                model_paid=paid[mask].sum(),
                model_included=included[mask].sum(),
                donor_unknown_mass=(w * (1 - counts["known"] / counts["n"])).sum(),
                donor_inclusion_low_mass=(
                    w * (counts["known"] - counts["none"]) / counts["n"]
                ).sum(),
                donor_inclusion_high_mass=(w * (1 - counts["none"] / counts["n"])).sum(),
            )
            for key in ["old", "new", "other", "cancel", "none"]:
                record["donor_" + key + "_mass"] = (w * counts[key] / counts["known"]).sum()
            result.append(record)


def supported_table(rows, rule):
    table = pd.DataFrame(rows)
    members = table.loc[table.policy.isin([rule["left"], rule["right"]])].copy()
    numeric = members.select_dtypes("number").columns
    w = np.where(members.policy == rule["right"], rule["weight"], 1 - rule["weight"])
    members[numeric] = members[numeric].mul(w, axis=0)
    mix = members.groupby(["definition", "scenario", "action"])[numeric].sum().reset_index()
    mix["policy"] = "ramp_mix"
    table = pd.concat([table, mix], ignore_index=True)
    table["model_cost_per_supported_inclusion"] = table.model_paid / table.model_included.replace(
        0, np.nan
    )
    return table


def slot_summary(frame, reach, masses, elapsed, scenario):
    """Cohort sums for each version, identified by its slot of publication."""
    offers = frame[Q].to_numpy()
    base = frame[BASE].to_numpy()
    rows = []
    for j in range(5):
        live = reach[:, j] * (offers[:, j] >= 0)
        for v in range(j + 1):
            event = masses[:, j, v]
            rows.append(
                dict(
                    scenario=scenario,
                    policy=frame.policy.iloc[0],
                    slot=j + 1,
                    publication_slot=v + 1,
                    active_attempt_mass=live.sum(),
                    first_hit_mass=event.sum(),
                    priority_paid=(np.maximum(offers[:, v], 0) * event).sum() / 1e9,
                    base_paid=(base[:, j] * event).sum() / 1e9,
                    seconds_mass=(elapsed[:, j] * event).sum(),
                )
            )
    return rows


def run(stage):
    dest = OUT / "replay" / stage
    dest.mkdir(parents=True, exist_ok=True)
    panel, env, rule, audit = archive_panel(stage)
    support_file = OUT / "support" / ("pilot" if stage == "pilot" else "") / "actions.parquet"
    actions = pd.read_parquet(support_file)
    audit["support_sha256"] = digest(support_file)
    laws = {s: {} for s in SCENARIOS}
    differences = []
    used_empirical = []
    supported = []
    slots = []
    detail_file = dest / "version_masses.parquet"
    writer = None
    try:
        for name, part in panel.groupby("policy"):
            part = part.sort_values("origin").reset_index(drop=True)
            origins = part.origin.to_numpy()
            born, steps, single = hazard_inputs(part, env)
            elapsed = np.maximum(
                0.0,
                (
                    env.time[origins[:, None] - env.first + np.arange(1, 6)]
                    - part.cutoff_ms.to_numpy()[:, None]
                )
                / 1000
                - 1,
            )
            donors = align_support(actions, origins, name, born)
            empirical, rates = empirical_rates(donors, born)
            pre = part[Q].to_numpy()
            for scenario in SCENARIOS:
                hazard = competing(born, steps, single, scenario)
                if scenario == "instant":
                    direct, _, _ = account(part, hazard, born, elapsed)
                    stats = {
                        "inclusion": "inclusion",
                        "priority_paid": "priority_paid",
                        "base_paid": "base_paid",
                        "paid": "paid",
                        "objective": "objective",
                        "penalty": "penalty",
                        "mass_seconds": "mass_latency_sec",
                        "mass_steps": "mass_steps",
                        "wait": "blocks_to_inclusion_or_deadline",
                    }
                    for new, old in stats.items():
                        np.testing.assert_allclose(direct[new], part[old], atol=1e-12, rtol=0)
                    for j in range(1, 5):
                        prev = pre[:, j - 1]
                        bump = (prev >= 0) & (pre[:, j] > prev)
                        prior_hazard = single[:, j, j - 1]
                        same = np.isclose(single[:, j, j], prior_hazard, atol=1e-14, rtol=0)
                        differences.append(
                            dict(
                                policy=name,
                                slot=j + 1,
                                raises=int(bump.sum()),
                                equal_old_new_hazard=int((bump & same).sum()),
                            )
                        )
                hazard = np.where(empirical[:, :, None], rates, hazard)
                result, reach, masses = account(part, hazard, born, elapsed)
                laws[scenario][name] = result.set_index("origin")[["day", "cutoff_ms", *FIELDS]]
                used_empirical.append(
                    dict(
                        scenario=scenario,
                        policy=name,
                        decision_slots=int(empirical.sum()),
                        reached_empirical_mass=(empirical * reach).sum(),
                        active_attempt_mass=((pre >= 0) * reach).sum(),
                    )
                )
                support_subset(donors, part, reach, masses, scenario, name, supported)
                slots.extend(slot_summary(part, reach, masses, elapsed, scenario))
                result["scenario"] = scenario
                result[Q] = pre
                # A version is labeled by the slot of its first publication.
                for j in range(5):
                    result[f"reach_{j + 1}"] = reach[:, j]
                    result[f"empirical_{j + 1}"] = empirical[:, j]
                    for v in range(j + 1):
                        result[f"inc_slot{j + 1}_version{v + 1}"] = masses[:, j, v]
                table = pa.Table.from_pandas(result, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(detail_file, table.schema, compression="zstd")
                writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    summaries, pairs, curves = [], [], {}
    for scenario, frames in laws.items():
        frames["ramp_mix"] = _mixture(frames, rule)
        absolute, contrasts = compare(frames, scenario)
        summaries.extend(absolute)
        pairs.extend(contrasts)
        curves[scenario] = {name: frame[FIELDS].mean() for name, frame in frames.items()}
    slot_table = pd.DataFrame(slots)
    arms = slot_table.loc[slot_table.policy.isin([rule["left"], rule["right"]])].copy()
    cols = ["active_attempt_mass", "first_hit_mass", "priority_paid", "base_paid", "seconds_mass"]
    w = np.where(arms.policy == rule["right"], rule["weight"], 1 - rule["weight"])
    arms[cols] = arms[cols].mul(w, axis=0)
    mix = arms.groupby(["scenario", "slot", "publication_slot"])[cols].sum().reset_index()
    mix["policy"] = "ramp_mix"
    slot_table = pd.concat([slot_table, mix], ignore_index=True)
    slot_table["conditional_hazard"] = (
        slot_table.first_hit_mass / slot_table.active_attempt_mass.replace(0, np.nan)
    )
    denom = slot_table.first_hit_mass.replace(0, np.nan)
    slot_table["cost_per_included"] = (slot_table.priority_paid + slot_table.base_paid) / denom
    slot_table["tip_per_included"] = slot_table.priority_paid / denom
    slot_table["seconds_per_included"] = slot_table.seconds_mass / denom
    roots, regions = tipping(curves)
    for name, table in [
        ("metrics", pd.DataFrame(summaries)),
        ("paired", pd.DataFrame(pairs)),
        ("version_by_slot", slot_table),
        ("tipping", roots),
        ("service_regions", regions),
        ("flat_response", pd.DataFrame(differences)),
        ("empirical_usage", pd.DataFrame(used_empirical)),
    ]:
        table.to_csv(dest / f"{name}.csv", index=False)
    supported_table(supported, rule).to_csv(dest / "supported_steps.csv", index=False)
    audit.update(
        scenarios=SCENARIOS,
        modelled_policies=POLICIES,
        probability_tolerance=1e-14,
        stages="pilot uses first 32 July 19 validation origins; test uses July 20–21",
        compare_kind="conditional on the execution scenario",
        scenario_origin_rows=pq.ParquetFile(detail_file).metadata.num_rows,
    )
    (dest / "reconciliation.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pilot", "test"], required=True)
    print(json.dumps(run(parser.parse_args().stage), indent=2))
