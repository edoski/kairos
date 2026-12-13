"""Confronto policy a legge fissa, isolato dagli archivi del paper. Eseguire come modulo."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_timing_cohort import DATASET_SHA256, PAPER_WINDOWS, load_paper_blocks, paper_origins
from .paper_timing_policy import COLUMNS

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/control_exp/paper_stopping"
PRIMARY_RESOLUTION = 128
CANDIDATES = ("student_conditional", "beta_conditional", "prototype_conditional")


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def role_frames(blocks, role):
    rows = paper_origins(blocks, role)
    # Quattro chiusure future diventano parent osservati solo se la policy ha atteso.
    closed = blocks.iloc[rows[0] : rows[-1] + 5][COLUMNS].reset_index(drop=True)
    return rows, closed


def run_kernels(blocks, role):
    from .stopping_kernels import archived_fits, replay_predictions, solve_grid

    train = paper_origins(blocks, "training")
    train_base = blocks.base_fee_per_gas.to_numpy()[train]
    rows, closed = role_frames(blocks, role)
    heads = np.arange(len(rows))
    actions = pd.DataFrame({"parent_height": closed.block_number.to_numpy()[heads]})
    convergence, waiting = [], []
    for law, fit in archived_fits(ROOT).items():
        print(f"{role} {law}", flush=True)
        reference = {}
        for res in [PRIMARY_RESOLUTION, 64, 256] if role == "validation" else [PRIMARY_RESOLUTION]:
            grid = solve_grid(fit, train_base, resolution=res)
            pred = grid.predict(closed)
            decisions = replay_predictions(pred, heads)
            now = pred["immediate_wei"]
            np.testing.assert_array_equal(now[heads], blocks.base_fee_per_gas.to_numpy()[rows + 1])
            if res == PRIMARY_RESOLUTION:
                reference = decisions
                for policy, (offset, expected) in decisions.items():
                    if not (np.all((offset >= 1) & (offset <= 5)) and np.isfinite(expected).all()):
                        raise ValueError(f"{law}/{policy}: azione o costo fuori dominio")
                    actions[f"{law}__{policy}__offset"] = offset
                    actions[f"{law}__{policy}__expected_wei"] = expected
                offsets = decisions["bellman"][0]
                for elapsed in range(5):
                    k = 5 - elapsed
                    active = offsets > elapsed
                    taken = offsets == elapsed + 1
                    state = heads[active] + elapsed
                    gap = (
                        (pred["wait_wei"][state, k - 2] / now[state] - 1) * 100
                        if k > 1
                        else np.array([])
                    )
                    if k > 1:
                        np.testing.assert_array_equal(
                            pred["wait_wei"][state, k - 2] < now[state], ~taken[active]
                        )
                    waiting.append(
                        dict(
                            law=law,
                            remaining=k,
                            reached=int(active.sum()),
                            submitted=int(taken.sum()),
                            forced=k == 1,
                            wait_minus_submit_pct=np.mean(gap) if gap.size else np.nan,
                            p10_pct=np.quantile(gap, 0.1) if gap.size else np.nan,
                            p90_pct=np.quantile(gap, 0.9) if gap.size else np.nan,
                        )
                    )
                continue
            for policy, (offset, expected) in decisions.items():
                target, ref_expected = reference[policy]
                fees = blocks.base_fee_per_gas.to_numpy()
                delta = (fees[rows + target] - fees[rows + offset]) / now[heads]
                convergence.append(
                    dict(
                        law=law,
                        policy=policy,
                        primary=PRIMARY_RESOLUTION,
                        comparison=res,
                        n=len(rows),
                        changed_pct=100 * np.mean(target != offset),
                        savings_delta_pp=100 * np.mean(delta),
                        mean_abs_expected_delta_pct=100
                        * np.mean(np.abs(expected - ref_expected) / now[heads]),
                    )
                )
    actions.to_parquet(OUT / f"ar_{role}.parquet", index=False)
    pd.DataFrame(waiting).to_csv(OUT / f"waiting_{role}.csv", index=False)
    if convergence:
        pd.DataFrame(convergence).to_csv(OUT / "ar_convergence_validation.csv", index=False)


def score(blocks, role):
    from .stopping_metrics import write_metrics

    rows = paper_origins(blocks, role)
    parent = blocks.block_number.to_numpy()[rows]
    archive = pd.read_parquet(OUT / f"archive_{role}.parquet")
    np.testing.assert_array_equal(archive.parent_height, parent)
    fees = blocks.base_fee_per_gas.to_numpy()[rows[:, None] + np.arange(1, 6)]
    for j in range(1, 6):
        np.testing.assert_array_equal(archive[f"base_plus_{j}_wei"], fees[:, j - 1])
    actions = {("kairos", p): archive[f"kairos_{p}"].to_numpy() for p in ("one_shot", "rolling")}
    actions.update(
        {
            ("reference", "immediate"): np.ones(len(rows), dtype=np.int8),
            ("reference", "deadline"): np.full(len(rows), 5, dtype=np.int8),
            ("reference", "oracle"): fees.argmin(axis=1) + 1,
        }
    )
    expected = {("reference", "immediate"): fees[:, 0]}
    differences = []
    for family in ("ar", "ml"):
        table = pd.read_parquet(OUT / f"{family}_{role}.parquet")
        np.testing.assert_array_equal(table.parent_height, parent)
        for col in table.columns:
            if not col.endswith("__offset"):
                continue
            law, policy, _ = col.split("__")
            offset = table[col].to_numpy()
            actions[(law, policy)] = offset
            cost_column = f"{law}__{policy}__expected_wei"
            if cost_column in table:
                expected[(law, policy)] = table[cost_column].to_numpy()
            elif policy != "reissued_rolling":
                raise ValueError(f"Costo ex ante mancante: {law}/{policy}")
            archive_law = "student_conditional_calibrated" if law == "student_calibrated" else law
            other = f"{archive_law}_fee_{policy}"
            if family == "ar" and other in archive:
                a = archive[other].to_numpy()
                differences.append(
                    dict(
                        law=law,
                        policy=policy,
                        n=len(rows),
                        changed_pct=100 * np.mean(a != offset),
                        savings_grid_minus_sobol_pp=100
                        * np.mean(
                            (
                                fees[np.arange(len(rows)), a - 1]
                                - fees[np.arange(len(rows)), offset - 1]
                            )
                            / fees[:, 0]
                        ),
                    )
                )
    write_metrics(OUT, blocks, rows, role, actions, expected)
    pd.DataFrame(differences).to_csv(OUT / f"grid_vs_archive_{role}.csv", index=False)


def freeze():
    results = pd.read_csv(OUT / "scores_validation.csv")
    fits = results[results.policy.eq("bellman")].set_index("law").loc[list(CANDIDATES)]
    winner = fits.selected_wei.idxmin()
    here = Path(__file__).parent
    files = sorted(here.glob("stopping_*.py")) + [Path(__file__)]
    files += [
        here / f
        for f in (
            "paper_ml_prototypes.py",
            "paper_ml_features.py",
            "paper_ml_paths.py",
            "paper_kairos_inference.py",
            "paper_timing_cohort.py",
            "paper_timing_policy.py",
            "paper_beta_fit.py",
            "paper_timing_metrics.py",
        )
    ]
    files += [
        ROOT / "docs/math_dev/audit_policy_timing_bellman.md",
        ROOT / "docs/math_dev/math_correction.md",
        ROOT / "outputs/control_exp/paper_timing/student_fit.csv",
        ROOT / "outputs/control_exp/paper_timing/student_calibration_manifest.json",
        ROOT / "outputs/control_exp/paper_timing_beta/beta_manifest.json",
        ROOT / "outputs/control_exp/paper_timing_ml/prototype_fit.pkl",
        ROOT / "outputs/control_exp/paper_timing_ml/prototype_fit.json",
        ROOT / "outputs/control_exp/paper_timing_ml/prototype_protocol.json",
        *(ROOT / "src/kairos" / f for f in ("modeling.py", "temporal.py", "min_block_fee.py")),
        *sorted((ROOT / "app/assets/models").glob("ethereum-k*.pte")),
        ROOT / "app/assets/models/manifest.json",
    ]
    files += [
        OUT / f
        for f in (
            "ar_validation.parquet",
            "ml_validation.parquet",
            "archive_validation.parquet",
            "scores_validation.csv",
        )
    ]
    lock = dict(
        role="validation",
        candidates_in_tie_order=CANDIDATES,
        validation_mean_wei=fits.selected_wei.to_dict(),
        winner=winner,
        comparator=f"{winner}/rolling",
        external_comparator="kairos/rolling",
        primary_resolution=PRIMARY_RESOLUTION,
        prototype_fullness_bins=4,
        primary_metric="paired mean realized wei/gas",
        bootstrap={"unit": "UTC day", "replicates": 5000, "seed": 2026, "sensitivity_days": 3},
        confirmation_parent_utc=["2027-01-01T00:00:00Z", "2027-02-15T00:00:00Z (exclusive)"],
        test_status="retrospective",
        independent_test_status="unopened",
        reservations_utc=["2026-07-23/2026-07-31", "2026-08-01/2026-08-14"],
        windows=PAPER_WINDOWS,
        dataset_sha256=DATASET_SHA256,
        python=platform.python_version(),
        sha256={str(p.relative_to(ROOT)): file_digest(p) for p in files},
    )
    path = OUT / "validation_lock.json"
    record = json.dumps(lock, indent=2) + "\n"
    if path.exists() and path.read_text() != record:
        raise ValueError("Il protocollo congelato differisce dal replay; confrontare le impronte.")
    if not path.exists():
        path.write_text(record)
    print("Candidato dalla sola validation:", winner, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["kernels", "score", "freeze"])
    parser.add_argument("--role", choices=["validation", "testing"], default="validation")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.stage == "freeze":
        freeze()
        return
    blocks = load_paper_blocks(ROOT)
    if args.stage == "kernels":
        run_kernels(blocks, args.role)
    else:
        score(blocks, args.role)


if __name__ == "__main__":
    main()
