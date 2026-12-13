"""Frozen July cohort, causal rolling quote, and exact external policy replay."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..e2e_validation import economics, policies, survival
from ..end_to_end import execution, study
from ..end_to_end.cohort import eligible_origins
from ..paper_timing_metrics import rolling_offsets

ROOT = Path(__file__).resolve().parents[4]
OLD = ROOT / study.OUT
TIMING = ROOT / "outputs/control_exp/paper_timing"


def load_cohort(split, pilot=False):
    if split not in ("validation", "test"):
        raise ValueError("Only the frozen July validation and test cohorts are allowed")
    frame = pd.read_parquet(OLD / "cohort/blocks.parquet")
    archived = pd.read_parquet(OLD / "cohort/episodes.parquet")
    eligible = eligible_origins(frame).reset_index(drop=True)
    if (
        not eligible.equals(archived)
        or eligible.day.min() != "2026-07-06"
        or eligible.day.max() != "2026-07-21"
    ):
        raise ValueError("Cohort differs from the allowlisted July episodes")
    origins = eligible.loc[eligible.split == split, "parent_height"].to_numpy()
    if len(origins) != {"validation": 1956, "test": 13141}[split]:
        raise ValueError("Unexpected split size")
    if pilot:
        origins = origins[:32]
    blocks = frame.set_index("parent_height", verify_integrity=True)
    common = blocks.loc[origins, ["day", "cutoff_ms", "x", "base_wei"]].copy()
    train = blocks.loc[(blocks.split == "train") & blocks.warmup_complete]
    for key, field in [("regime_fullness", "x"), ("regime_base", "base_wei")]:
        edges = np.quantile(train[field], [1 / 3, 2 / 3])
        common[key] = np.array(["T1", "T2", "T3"])[np.searchsorted(edges, common[field])]
    return origins, common, blocks


def penalty_wei(sigma=4):
    if sigma not in (3, 4, 5):
        raise ValueError("Only M3, M4 and M5 were frozen")
    return json.loads((ROOT / study.PILOT / "phase7_5/configuration.json").read_text())[
        "penalties_wei"
    ][str(sigma)]


def baseline_plans(origins, blocks, penalty):
    """Regenerate archived rolling submit slots; all bids refer to a still-live order."""
    heads = pd.read_parquet(TIMING / "kairos_ethereum_actions.parquet")
    if not np.all(np.diff(heads.parent_block) == 1):
        raise ValueError("Discontinuous KAIROS head records")
    predictions = {k: heads[f"action_k{k}"].fillna(-2).to_numpy(np.int8) + 1 for k in (5, 4, 3, 2)}
    submit = rolling_offsets(predictions, origins - int(heads.parent_block.iloc[0]))
    parents = origins + submit - 1
    archive = pd.read_parquet(OLD / "rolling_actions.parquet").set_index("origin").loc[origins]
    if not np.array_equal(parents, archive.submit_parent) or not np.array_equal(
        submit, archive.submit_step
    ):
        raise ValueError("Replayed rolling slots differ from the original decisions")
    quoted = blocks.loc[parents]
    if (
        not np.array_equal(quoted.p50_wei, archive.tip_p50_wei)
        or (quoted.p50_source_height > parents).any()
    ):
        raise ValueError("Old class-specific quotation fails the closed-parent audit")
    plans = {
        "rolling_p50": study.held_quotes(submit, quoted.all_tx_gas_weighted_p50_wei, penalty),
        "rolling_legacy_p50": study.held_quotes(submit, quoted.p50_wei, penalty),
    }
    for start, stop in policies.RAMPS:
        offers = np.rint(np.geomspace(start * policies.MILLION, stop * policies.MILLION, 5)).astype(
            np.int64
        )
        plans[f"rise_{start}_{stop}m"] = policies.scheduled(
            np.ones(len(origins), int), np.minimum(offers, int(penalty))
        )
    return plans


def load_evaluators():
    history = survival.load_environment(ROOT)
    if history.variant != "history":
        raise ValueError("Unexpected result of the original July validation selection")
    return {"history": history, "original": execution.load_environment(ROOT)}


def score(env, origins, common, blocks, plan, penalty, name, *, can_include=None):
    if not np.array_equal(origins, common.index) or np.any(np.diff(origins) <= 0):
        raise ValueError("Origins must be unique, sorted and aligned to the cohort")
    fees = np.column_stack([blocks.loc[origins + j, "base_wei"] for j in range(1, 6)])
    known = np.column_stack([blocks.loc[origins + j, "next_base_wei"] for j in range(5)])
    if not np.array_equal(known, fees):
        raise ValueError("Canonical child base fee differs from deterministic parent quote")
    times = env.time[origins[:, None] - env.first + np.arange(6)]
    if not np.array_equal(times[:, 0], common.cutoff_ms):
        raise ValueError("Decision cutoff differs between market and evaluator")
    table = economics.episode_table(
        env, origins, common, fees, times, plan, penalty, name, False, False, False, can_include
    )
    p = table[[f"p_{i}" for i in range(1, 6)]].to_numpy()
    support = table[[f"support_{i}" for i in range(1, 6)]].to_numpy()
    _, reach = economics.outcome(p)
    active = plan >= 0
    before = np.column_stack((np.full(len(plan), -1), plan[:, :-1]))
    fresh = active & (before == -1)
    pending = active & (before >= 0)
    table["replacement_mass"] = (reach * pending * (plan > before)).sum(axis=1)
    table["fresh_attempt_mass"] = (reach * fresh).sum(axis=1)
    table["unsupported_fresh_mass"] = (reach * fresh * ~support).sum(axis=1)
    table["pending_attempt_mass"] = (reach * pending).sum(axis=1)
    table["unsupported_pending_mass"] = (reach * pending * ~support).sum(axis=1)
    table["blocks_to_inclusion_or_deadline"] = reach.sum(axis=1)
    table["submit_hits_first_minimum"] = np.where(
        table.submit_step > 0, table.submit_step == fees.argmin(axis=1) + 1, np.nan
    )
    for i in range(5):
        table[f"base_wei_{i + 1}"] = fees[:, i]
    return table


def common_inclusions(left, right):
    """Integrate common uniforms by slot, shared across policies, exactly on each market tape."""
    if not np.array_equal(left.origin, right.origin) or left.origin.duplicated().any():
        raise ValueError("Common inclusions require identical, unique, ordered origins")
    hazards = [df[[f"p_{i}" for i in range(1, 6)]].to_numpy() for df in (left, right)]
    both_alive = 1 - np.maximum(*hazards)
    both_before = np.cumprod(np.column_stack((np.ones(len(left)), both_alive[:, :-1])), axis=1)
    result = {"origin": left.origin.to_numpy()}
    common_masses = []
    for frame, own, other, name in [
        (left, hazards[0], hazards[1], "left"),
        (right, hazards[1], hazards[0], "right"),
    ]:
        own_mass, _ = economics.outcome(own)
        # If only this policy hits here, the other may still hit later on the shared tape.
        other_misses_later = np.cumprod(
            np.column_stack((np.ones(len(left)), 1 - other[:, 1:][:, ::-1])), axis=1
        )[:, ::-1]
        one_policy_only = both_before * np.maximum(own - other, 0) * other_misses_later
        common = own_mass - one_policy_only
        fees = frame[[f"base_wei_{i}" for i in range(1, 6)]].to_numpy()
        bids = frame[[f"q_{i}" for i in range(1, 6)]].to_numpy()
        result[f"{name}_paid_both"] = (common * (fees + np.maximum(bids, 0))).sum(axis=1) / 1e9
        common_masses.append(common.sum(axis=1))
    if not np.allclose(*common_masses, rtol=0, atol=1e-12):
        raise AssertionError("Joint common-inclusion probability did not reconcile")
    result["both_included"] = common_masses[0]
    return pd.DataFrame(result)


def verify_archived_replay():
    """Re-score the compatible paths and compare against retained per-origin evidence."""
    envs = load_evaluators()
    count = 0
    max_error = 0.0
    checked = economics.METRICS + [
        f"{stem}_{j}" for stem in ("q", "p", "inc", "support") for j in range(1, 6)
    ]
    for split in ("validation", "test"):
        origins, common, blocks = load_cohort(split)
        plans = baseline_plans(origins, blocks, penalty_wei())
        for name, env in envs.items():
            recorded = "improved" if name == "history" else "original"
            path = ROOT / economics.OUT / split / f"{recorded}.parquet"
            for key, plan in plans.items():
                if key == "rolling_p50":
                    continue  # The all-transactions parent quote is new in this study.
                old_name = "rolling_p50" if key == "rolling_legacy_p50" else key
                expected = pd.read_parquet(
                    path, filters=[("policy", "==", old_name)], columns=["origin", *checked]
                ).sort_values("origin")
                if not np.array_equal(expected.origin, origins):
                    raise ValueError(f"Archived cohort mismatch for {old_name}")
                actual = score(env, origins, common, blocks, plan, penalty_wei(), key)
                error = np.abs(
                    actual[checked].to_numpy(dtype=float) - expected[checked].to_numpy(dtype=float)
                ).max()
                if not np.isfinite(error) or error > 1e-12:
                    raise ValueError(f"{split}/{name}/{key} differs from archive by {error}")
                count += len(expected)
                max_error = max(float(error), max_error)
    return {
        "origin_policy_evaluator_rows": count,
        "max_absolute_error": max_error,
        "compared_columns": checked,
    }


if __name__ == "__main__":
    print(json.dumps(verify_archived_replay(), indent=2))
