"""Identity and empirical bid support of the July-only calibrated queue sensitivity."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ..end_to_end.cohort import DAYS
from ..end_to_end.laurent import ALPHAS
from ..mempool_audit import sha256
from .inputs_calibration import score

DATA = Path("outputs/control_exp")
OUT = DATA / "laurent_benchmark/inputs"
CAL = OUT.parent / "calibrated"
HIST = DATA / "e2e_validation/histories"
COLUMNS = [
    "parent_height",
    "tx_hash",
    "group",
    "q_wei",
    "y5",
    "basis",
    "age_ms",
    "lag_ms",
    "day",
    "split",
]


def population():
    filters = [
        ("population", "==", "fresh"),
        ("common_economic_origin", "==", True),
        ("wide_cap", "==", True),
        ("prior_alternatives", "==", 0),
        ("basis", "!=", "spent_before_origin"),
    ]
    all_days = pd.concat(
        [
            pd.read_parquet(HIST / f"landmarks_{d}.parquet", columns=COLUMNS, filters=filters)
            for d in DAYS
        ],
        ignore_index=True,
    )
    merged = pd.read_parquet(HIST / "landmarks.parquet", columns=COLUMNS, filters=filters)
    pd.testing.assert_frame_equal(
        all_days.sort_values("tx_hash").reset_index(drop=True),
        merged.sort_values("tx_hash").reset_index(drop=True),
    )
    if (
        all_days.tx_hash.duplicated().any()
        or all_days["group"].duplicated().any()
        or not all_days.age_ms.eq(0).all()
        or not all_days.lag_ms.between(1, 1000).all()
    ):
        raise ValueError("Repeated identity, non-fresh, or non-incident sample")
    all_days["sender"] = all_days["group"].str.rsplit(":", n=1).str[0]
    splits = {s: rows for s, rows in all_days.groupby("split")}
    counts = [
        dict(
            split=s,
            n=len(rows),
            parents=rows.parent_height.nunique(),
            groups=rows["group"].nunique(),
            senders=rows.sender.nunique(),
            positive=int(rows.y5.eq(1).sum()),
            negative=int(rows.y5.eq(0).sum()),
            censored=int(rows.y5.isna().sum()),
            first_day=rows.day.min(),
            last_day=rows.day.max(),
        )
        for s, rows in splits.items()
    ]
    pd.DataFrame(counts).to_csv(OUT / "calibrated_population.csv", index=False)
    overlaps = []
    for a, b in combinations(["train", "validation", "test"], 2):
        shared = {
            k: len(set(splits[a][k]) & set(splits[b][k]))
            for k in ("sender", "group", "tx_hash", "parent_height")
        }
        if (
            shared["group"]
            or shared["tx_hash"]
            or shared["parent_height"]
            or splits[a].day.max() >= splits[b].day.min()
        ):
            raise ValueError(f"Role contamination: {a} -> {b}")
        overlaps.append(dict(left=a, right=b, **shared))
    pd.DataFrame(overlaps).to_csv(OUT / "calibrated_overlap.csv", index=False)
    return all_days


def check_fit(train):
    model = json.loads((CAL / "fit.json").read_text())
    parts = []
    for day in sorted(train.day.unique()):
        path = CAL / f"train_{day}.parquet"
        if model["training"].get(path.name) != sha256(path):
            raise ValueError(f"Fit source changed: {day}")
        parts.append(pd.read_parquet(path))
    fit = pd.concat(parts, ignore_index=True)
    cols = ["day", "parent_height", "tx_hash", "q_wei", "y5"]
    pd.testing.assert_frame_equal(
        train[cols].sort_values("tx_hash").reset_index(drop=True),
        fit[cols].sort_values("tx_hash").reset_index(drop=True),
        check_dtype=False,
    )
    if (
        model["total"] != len(train)
        or model["known"] != train.y5.count()
        or model["max_train_q"] != train.loc[train.y5.notna(), "q_wei"].max()
    ):
        raise ValueError("Fit includes incompatible labels or prices")
    known = fit.loc[fit.y5.notna()]
    beta = np.asarray(model["beta"])
    if np.any(beta[1:] < 0) or not np.isfinite(beta).all():
        raise ValueError("Invalid monotone coefficients")
    successes = known.successes.to_numpy()
    log_odds = np.log((successes + 0.5) / (100.5 - successes))
    price = np.log1p(known.q_wei.to_numpy() / 1e6)
    x = np.column_stack((np.ones(len(known)), log_odds, price))
    estimated = expit(x @ beta)
    gradient = x.T @ (estimated - known.y5.to_numpy())
    gradient[1:] += beta[1:]
    violation = gradient.copy()
    for i in [1, 2]:
        if beta[i] == 0:
            violation[i] = min(0, gradient[i])
    scaled = abs(violation).max() / len(known)
    if scaled > 1e-6:
        raise ValueError("Per-observation gradient violates the convex optimum conditions")
    receipt = dict(
        known=len(known),
        total=len(fit),
        free_or_sign_violating_score=violation.tolist(),
        max_kkt_per_observation=float(scaled),
        gradient_tolerance=1e-6,
        fit_sha256=sha256(CAL / "fit.json"),
    )
    (OUT / "calibrated_fit_verified.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return fit


def signed_support(queries, signed):
    """Integer distance and price overlap, with no arbitrary match tolerance."""
    q = np.asarray(queries, dtype="int64")
    prices, counts = np.unique(np.asarray(signed, dtype="int64"), return_counts=True)
    if not len(prices):
        raise ValueError("Empty signed-price reference")
    right = np.searchsorted(prices, q).clip(0, len(prices) - 1)
    left = np.maximum(0, right - 1)
    distance = np.minimum(abs(q - prices[left]), abs(prices[right] - q))
    return (
        distance,
        np.where(prices[right] == q, counts[right], 0),
        (q >= prices[0]) & (q <= prices[-1]),
    )


def paired_brier(period, hours):
    """Both probabilities face the same unknown binary outcome on censored hashes."""
    y = period.y5.to_numpy()
    cal, raw = period.p_cal.to_numpy(), period.p_raw.to_numpy()
    d0, d1 = cal**2 - raw**2, (1 - cal) ** 2 - (1 - raw) ** 2
    known = np.where(y == 1, d1, d0)
    lower = np.where(np.isnan(y), np.minimum(d0, d1), known)
    upper = np.where(np.isnan(y), np.maximum(d0, d1), known)
    g = (
        pd.DataFrame(dict(hour=period.hour, n=1, lower=lower, upper=upper))
        .groupby("hour")
        .sum()
        .reindex(hours, fill_value=0)
    )
    rng = np.random.default_rng(20261211)
    samples = np.zeros((5000, 3))
    for _, day in g.groupby(g.index // 24):
        indices = rng.integers(len(day), size=(len(samples), len(day)))
        samples += day.to_numpy()[indices].sum(axis=1)
    samples = samples[samples[:, 0] > 0]
    return dict(
        n=len(y),
        delta_low=lower.mean(),
        delta_high=upper.mean(),
        delta_lower95=np.quantile(samples[:, 1] / samples[:, 0], 0.025),
        delta_upper95=np.quantile(samples[:, 2] / samples[:, 0], 0.975),
        estimand="Brier calibrated - raw at own signed fees",
        replicates=len(samples),
        seed=20261211,
    )


def check_actions(pop, role, fit):
    train = pop.loc[pop.split.eq("train") & pop.y5.notna()].copy()
    period = pop.loc[pop.split.eq(role)].copy()
    predictions = pd.read_parquet(CAL / f"observed_{role}.parquet")
    link = ["day", "parent_height", "tx_hash", "q_wei"]
    period = period.merge(
        predictions[link + ["p_cal", "p_raw", "y5"]],
        on=link,
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("", "_model"),
    )
    if not period._merge.eq("both").all():
        raise ValueError("Unmatched held-out original identity")
    pd.testing.assert_series_equal(period.y5, period.y5_model, check_names=False)
    actions = (
        pd.read_parquet(CAL / f"actions_{role}.parquet")
        .sort_values(["parent_height", "alpha"])
        .reset_index(drop=True)
    )
    expected = pd.read_parquet(
        DATA / "end_to_end/cohort/episodes.parquet", filters=[("split", "==", role)]
    ).parent_height
    if (
        actions.duplicated(["parent_height", "alpha"]).any()
        or set(actions.alpha) != set(ALPHAS)
        or not actions.groupby("alpha").parent_height.apply(lambda h: set(h) == set(expected)).all()
    ):
        raise ValueError("Incomplete quote roster")
    blk = pd.read_parquet(
        DATA / "end_to_end/cohort/blocks.parquet",
        columns=["parent_height", "x", "base_wei", "warmup_complete", "split", "cutoff_ms"],
    ).set_index("parent_height")
    warm = blk.loc[blk.split.eq("train") & blk.warmup_complete]
    for col, name in [("base_wei", "base_tertile"), ("x", "fullness_tertile")]:
        bounds = np.quantile(warm[col], [1 / 3, 2 / 3])
        for frame in [train, actions]:
            frame[name] = np.searchsorted(bounds, frame.parent_height.map(blk[col]))
    for key, idx in actions.groupby(["base_tertile", "fullness_tertile"]).groups.items():
        subset = train[train.base_tertile.eq(key[0]) & train.fullness_tertile.eq(key[1])]
        if not len(subset):
            actions.loc[
                idx,
                [
                    "train_regime_distance_wei",
                    "train_regime_exact_hashes",
                    "train_regime_bracketed",
                ],
            ] = [np.nan, 0, False]
            continue
        d, n, b = signed_support(actions.loc[idx, "q_wei"], subset.q_wei)
        actions.loc[idx, "train_regime_distance_wei"] = d
        actions.loc[idx, "train_regime_exact_hashes"] = n
        actions.loc[idx, "train_regime_bracketed"] = b
    actions["train_distance_wei"], actions["train_exact_hashes"], actions["train_bracketed"] = (
        signed_support(actions.q_wei, train.q_wei)
    )
    # The calibrator has two covariates: fee and number of successful queue traces.
    counts = np.rint(100 * actions.raw_at_quote).astype("int64")
    np.testing.assert_allclose(counts.to_numpy() / 100, actions.raw_at_quote, rtol=0, atol=1e-14)
    actions["successes"] = counts
    joint = (
        fit.dropna(subset=["y5"])
        .groupby(["q_wei", "successes"])
        .size()
        .rename("train_joint_exact_hashes")
    )
    actions = actions.join(joint, on=["q_wei", "successes"], validate="many_to_one")
    actions["train_joint_exact_hashes"] = actions.train_joint_exact_hashes.fillna(0).astype(int)
    # Match each quote against every first-signed, wide-cap observed hash at its own parent.
    candidates = actions[["parent_height", "alpha", "q_wei"]].merge(
        period[["parent_height", "q_wei", "tx_hash", "y5"]],
        on="parent_height",
        suffixes=("", "_signed"),
    )
    candidates["distance"] = (candidates.q_wei - candidates.q_wei_signed).abs()
    candidates["exact"] = candidates.distance.eq(0)
    info = candidates.groupby(["parent_height", "alpha"]).agg(
        parent_distance_wei=("distance", "min"),
        parent_exact_hashes=("exact", "sum"),
        parent_signed_hashes=("tx_hash", "count"),
    )
    actions = actions.join(info, on=["parent_height", "alpha"], validate="one_to_one")
    actions[["parent_exact_hashes", "parent_signed_hashes"]] = (
        actions[["parent_exact_hashes", "parent_signed_hashes"]].fillna(0).astype(int)
    )
    rows = []
    for a, part in actions.groupby("alpha"):
        record = dict(
            alpha=a,
            origins=len(part),
            distinct_bids=part.q_wei.nunique(),
            training_exact_covariates_origins=int(part.train_joint_exact_hashes.gt(0).sum()),
            contained_within_train_bid_range=int(part.train_bracketed.sum()),
            parent_with_signed=int(part.parent_signed_hashes.gt(0).sum()),
        )
        for name in ["parent", "train", "train_regime"]:
            record[f"{name}_exact_origins"] = int(part[f"{name}_exact_hashes"].gt(0).sum())
            d = part[f"{name}_distance_wei"].dropna()
            record[f"{name}_distance_wei_median"] = d.median()
            record[f"{name}_distance_wei_p90"] = d.quantile(0.9)
        rows.append(record)
    pd.DataFrame(rows).to_csv(OUT / f"calibrated_bid_support_{role}.csv", index=False)
    actions.to_parquet(OUT / f"calibrated_bid_support_{role}.parquet", index=False)
    period["hour"] = period.parent_height.map(blk.cutoff_ms) // 3_600_000
    hours = np.sort(np.unique(expected.map(blk.cutoff_ms) // 3_600_000))
    period["p_pred"] = period.p_cal
    pd.DataFrame([paired_brier(period, hours)]).to_csv(
        OUT / f"calibrated_brier_delta_{role}.csv", index=False
    )
    scores = [dict(scope="all", **score(period, hours))]
    for a, match in candidates[candidates.exact].groupby("alpha"):
        sampled = period.loc[period.tx_hash.isin(match.tx_hash)]
        scores.append(dict(scope=f"exact_{int(100 * a)}", **score(sampled, hours)))
    pd.DataFrame(scores).to_csv(OUT / f"calibrated_factual_{role}.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["population", "fit", "validation", "test"])
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    frame = population()
    if args.stage != "population":
        fit_rows = check_fit(frame.loc[frame.split.eq("train")])
        if args.stage in ("validation", "test"):
            check_actions(frame, args.stage, fit_rows)
