"""Combine complete days and audit the Laurent predictor on genuinely observed arrival fees."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .laurent import ALPHAS, DONORS, OUTPUT, SEED, day_inputs, quote, thresholds


def summarize():
    folder = OUTPUT / "laurent"
    canonical = Path(__file__).with_name("laurent_freeze.json").read_bytes()
    archived = folder / "freeze.json"
    if archived.exists() and archived.read_bytes() != canonical:
        raise ValueError("Archived and pre-replay Laurent specifications differ")
    if not archived.exists():
        archived.write_bytes(canonical)
    freeze = json.loads(canonical)
    current = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in freeze["sources"]
    }
    if current != freeze["sources"]:
        review = json.loads(Path(__file__).with_name("laurent_source_review.json").read_text())
        if review["original_sources"] != freeze["sources"] or review["reviewed_sources"] != current:
            raise ValueError(
                "Current Laurent sources match neither the freeze nor its checked replay"
            )
    days = ["2026-07-19", "2026-07-20", "2026-07-21"]
    actions = pd.concat(
        [pd.read_parquet(folder / f"actions_{d}.parquet") for d in days], ignore_index=True
    )
    truth = pd.read_parquet(OUTPUT / "cohort/episodes.parquet")
    desired = truth.loc[truth.split.isin(["validation", "test"]), "parent_height"]
    assert (
        len(actions) == 4 * len(desired)
        and not actions.duplicated(["parent_height", "alpha"]).any()
    )
    assert set(actions.parent_height) == set(desired) and set(actions.alpha) == set(ALPHAS)
    assert (actions.p_pred[actions.feasible] >= actions.alpha[actions.feasible]).all()
    actions = actions.sort_values(["parent_height", "alpha"])
    assert actions.groupby("parent_height").q_wei.diff().fillna(0).ge(0).all()
    actions.to_parquet(OUTPUT / "laurent_actions.parquet", index=False)
    actions.groupby(["day", "alpha"]).agg(
        n=("q_wei", "size"),
        mean_wei=("q_wei", "mean"),
        median_wei=("q_wei", "median"),
        p_pred=("p_pred", "mean"),
        feasible=("feasible", "mean"),
    ).to_csv(folder / "quoted.csv")
    samples = pd.concat(
        [pd.read_parquet(folder / f"calibration_{d}.parquet") for d in days], ignore_index=True
    )
    samples["known"] = (samples.resolved).astype(int)
    samples["y_lower"] = samples.included_within_5.astype(int)
    samples["y_upper"] = (~samples.resolved | samples.included_within_5).astype(int)
    samples["resolved_brier"] = np.where(
        samples.resolved, (samples.p_pred - samples.y_lower) ** 2, np.nan
    )
    samples["bin"] = pd.cut(
        samples.p_pred, np.r_[np.arange(0, 1, 0.1), 1.0], include_lowest=True, duplicates="drop"
    )
    rows = []
    for key, frame in samples.groupby("day"):
        for bucket, selection in [("all", frame), *list(frame.groupby("bin", observed=True))]:
            rows.append(
                dict(
                    day=key,
                    bin=str(bucket),
                    count=len(selection),
                    resolved=selection.known.sum(),
                    mean_prediction=selection.p_pred.mean(),
                    observed_lower=selection.y_lower.mean(),
                    observed_upper=selection.y_upper.mean(),
                    positive_if_resolved=selection.loc[selection.resolved, "y_lower"].mean(),
                    brier_if_resolved=selection.resolved_brier.mean(),
                )
            )
    pd.DataFrame(rows).to_csv(folder / "observed_calibration.csv", index=False)
    at_quotes = samples.merge(
        actions, on=["day", "parent_height"], suffixes=("_observed", "_quote")
    )
    at_quotes["exact_match"] = at_quotes.tip_wei == at_quotes.q_wei
    at_quotes["split"] = np.where(at_quotes.day == days[0], "validation", "test")
    grouped = at_quotes.groupby(["split", "alpha"])
    match_stats = grouped.exact_match.agg(["size", "sum", "mean"]).rename(
        columns={"size": "attempts", "sum": "matches", "mean": "match_fraction"}
    )
    matches = at_quotes.loc[at_quotes.exact_match].groupby(["split", "alpha"])
    match_stats.join(matches[["p_pred_quote", "y_lower", "y_upper"]].mean()).to_csv(
        folder / "observed_at_quote.csv"
    )
    # Confidence intervals conditional on these two dates, with complete UTC
    # hours as clusters. Reuse the same resampled hours for the four alphas.
    clock = pd.read_parquet(
        OUTPUT / "cohort/blocks.parquet", columns=["parent_height", "timestamp"]
    )
    exact = at_quotes.loc[(at_quotes.split == "test") & at_quotes.exact_match].merge(
        clock, on="parent_height"
    )
    exact["hour"] = exact.timestamp // 3600
    test_clock = truth.loc[truth.split == "test", ["parent_height", "day"]].merge(
        clock, on="parent_height"
    )
    test_clock["hour"] = test_clock.timestamp // 3600
    hours = sorted(test_clock.hour.unique())
    rng = np.random.default_rng(SEED)
    by_day = test_clock.groupby("day").hour.unique()
    draws = np.column_stack(
        [rng.choice(np.searchsorted(hours, day), size=(2000, len(day))) for day in by_day]
    )
    intervals = []
    for a in ALPHAS:
        cohort = exact.loc[exact.alpha == a]
        tab = cohort.groupby("hour").y_lower.agg(["sum", "count"]).reindex(hours, fill_value=0)
        counts = tab["count"].to_numpy()[draws].sum(axis=1)
        vals = tab["sum"].to_numpy()[draws].sum(axis=1)[counts > 0] / counts[counts > 0]
        intervals.append(
            (
                a,
                len(cohort),
                cohort.y_lower.mean(),
                *np.quantile(vals, [0.025, 0.975]),
                cohort.p_pred_quote.mean(),
            )
        )
    intervals = pd.DataFrame(intervals, columns=["alpha", "n", "observed", "lo", "hi", "forecast"])
    intervals.to_csv(folder / "matched_bootstrap.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    idx = np.arange(len(intervals))
    y = intervals.observed.to_numpy()
    ax.errorbar(
        idx - 0.06,
        y,
        yerr=[y - intervals.lo, intervals.hi - y],
        fmt="o",
        capsize=4,
        color="#093e50",
        label="Inclusione osservata con IC condizionato ai due giorni",
    )
    ax.scatter(
        idx + 0.06, intervals.forecast, color="#a34a24", marker="D", label="Probabilità prevista"
    )
    ax.set_xticks(
        idx, [f"{a:.0%}  (n={n})" for a, n in zip(intervals.alpha, intervals.n, strict=True)]
    )
    ax.set_xlabel("Target richiesto e numero di offerte coincidenti")
    ax.set_ylabel("Probabilità entro cinque blocchi")
    ax.set_ylim(min(0.75, intervals.lo.min() - 0.03), 1.025)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_title("Transazioni osservate allo stesso prezzo proposto dal benchmark")
    ax.legend(loc="lower center", fontsize=8)
    ax.grid(axis="y", alpha=0.22)
    fig.savefig(folder / "observed_at_quote.png", dpi=165)
    plt.close(fig)
    mc = pd.read_csv(folder / "convergence_pilot.csv")
    (
        mc.assign(
            fee_matches=mc.mc_q == mc.exact_q,
            prob_abs_err=(mc.exact_probability_at_mc_q - mc.mc_probability).abs(),
        )
        .groupby("scenarios")
        .agg(
            cases=("alpha", "size"),
            agreement=("fee_matches", "mean"),
            mean_probability_error=("prob_abs_err", "mean"),
            max_probability_error=("prob_abs_err", "max"),
        )
        .to_csv(folder / "convergence_summary.csv")
    )


def audit_assumptions():
    """Validation-only, predeclared ±10 percentage points of physical block gas capacity."""
    folder = OUTPUT / "laurent"
    day = "2026-07-19"
    blocks = pd.read_parquet(OUTPUT / "cohort/blocks.parquet", filters=[("day", "==", day)])
    blocks = blocks.sort_values("parent_height").reset_index(drop=True)
    starts = pd.read_parquet(OUTPUT / "cohort/episodes.parquet", filters=[("day", "==", day)])
    origins = (
        starts.sort_values("parent_height").parent_height - blocks.parent_height.iloc[0]
    ).to_numpy()
    raw = Path("outputs/control_exp/mempool_pilot") / day / f"{day}.csv.zip"
    tx, chain, _ = day_inputs(day, blocks, raw)
    rows = []
    for direction in [-0.1, 0.1]:
        alternative = chain.copy()
        alternative[:, 4] = np.clip(np.rint(chain[:, 4] + direction * chain[:, 2]), 0, chain[:, 2])
        matrix = thresholds(tx, alternative, origins)
        for h, sample in zip(origins, matrix, strict=True):
            for a in ALPHAS:
                q, p, f = quote(np.sort(sample), a)
                rows.append((int(blocks.parent_height.iloc[h]), direction, a, q, p, f))
    pd.DataFrame(
        rows, columns=["parent_height", "capacity_shift", "alpha", "q_wei", "p_pred", "feasible"]
    ).to_parquet(folder / "validation_capacity_sensitivity.parquet", index=False)
    # Hourly deterministic validation origins describe the uncertainty of the queue.
    audit = []
    for h in origins[::300]:
        before = (tx[:, 7] >= 0) & (tx[:, 7] <= h)
        anchors = np.full(tx[:, 0].max() + 1, -1)
        np.maximum.at(anchors, tx[before, 0], tx[before, 1] + 1)
        pending = (tx[:, 5] <= h) & (tx[:, 6] > h) & ~before & (tx[:, 1] >= anchors[tx[:, 0]])
        # Count marked *rows* duplicated by the bootstrap against the visible queue.
        arrivals = tx[:, 8]
        all_eligible = (arrivals > h - DONORS - 4) & (arrivals <= h)
        p = np.flatnonzero(all_eligible)
        repeats, donor_count = [], []
        for start in range(h - DONORS - 4, h - 4):
            rows_d = p[(arrivals[p] > start) & (arrivals[p] <= start + 5) & (tx[p, 5] > start)]
            repeats.append(pending[rows_d].sum())
            donor_count.append(len(rows_d))
        audit.append(
            dict(
                parent_height=int(blocks.parent_height.iloc[h]),
                visible=int(pending.sum()),
                unanchored_fraction=float(np.mean(anchors[tx[pending, 0]] < 0)),
                donor_rows=sum(donor_count),
                cloned_rows_still_pending=sum(repeats),
                cloned_fraction=sum(repeats) / sum(donor_count),
            )
        )
    pd.DataFrame(audit).to_csv(folder / "validation_queue_audit.csv", index=False)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--sensitivity"]:
        audit_assumptions()
    else:
        summarize()
