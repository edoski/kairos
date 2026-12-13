"""Fixed train-only calibration of the adapted five-block queue, scored at signed fees."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from ..end_to_end import laurent
from ..end_to_end.cohort import DAYS, VALIDATION_DAY

DATA = Path("outputs/control_exp")
STUDY = DATA / "laurent_benchmark"
OUT = STUDY / "calibrated"
PROTOCOL = Path("docs/math_dev/protocollo_benchmark_laurent.md")
TRAIN = tuple(day for day in DAYS if day < VALIDATION_DAY)


def hashfile(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def landmarks(day):
    path = DATA / "e2e_validation/histories" / f"landmarks_{day}.parquet"
    frame = pd.read_parquet(path)
    rows = frame.loc[
        frame.population.eq("fresh")
        & frame.wide_cap
        & frame.common_economic_origin
        & frame.basis.ne("spent_before_origin")
        & frame.prior_alternatives.eq(0),
        ["parent_height", "tx_hash", "q_wei", "y5", "day"],
    ].copy()
    if rows.tx_hash.duplicated().any() or not rows.day.eq(day).all():
        raise ValueError(f"Duplicated or misdated factual observations on {day}")
    return rows.reset_index(drop=True)


def attach_queue(rows, origins, thresholds):
    positions = pd.Index(origins).get_indexer(rows.parent_height)
    if np.any(positions < 0):
        raise ValueError("A factual origin has no queue")
    rows = rows.copy()
    rows["successes"] = (thresholds[positions] <= rows.q_wei.to_numpy()[:, None]).sum(axis=1)
    return rows


def capacity_ceiling(thresholds):
    # The C++ worker returns INT64_MAX/2 when none of the five blocks can fit the target.
    return (thresholds < np.iinfo(np.int64).max // 2).mean(axis=1)


def train_day(day):
    if day not in TRAIN:
        raise ValueError("Calibration uses the training period only")
    blocks = pd.read_parquet(
        laurent.OUTPUT / "cohort/blocks.parquet", filters=[("day", "==", day)]
    ).sort_values("parent_height")
    archive = DATA / "phase7_6/days" / day / f"{day}.csv.zip"
    start = time.monotonic()
    raw, chain, _ = laurent.day_inputs(day, blocks, archive)
    rows = landmarks(day)
    origins = np.unique(rows.parent_height)
    simulated = laurent.thresholds(raw, chain, origins - blocks.parent_height.iloc[0])
    rows = attach_queue(rows, origins, simulated)
    path = OUT / f"train_{day}.parquet"
    rows.to_parquet(path.with_suffix(".tmp"), index=False)
    path.with_suffix(".tmp").replace(path)
    print(day, len(rows), f"{time.monotonic() - start:.1f} s", flush=True)


def design(count, q, max_q):
    score = logit((count + 0.5) / (laurent.DONORS + 1))
    bid = np.log1p(np.minimum(q, max_q) / 1e6)
    return np.column_stack((np.ones_like(score), score, bid))


def fit(frame):
    known = frame.dropna(subset=["y5"])
    qmax = int(known.q_wei.max())
    X = design(known.successes.to_numpy(), known.q_wei.to_numpy(), qmax)
    y = known.y5.to_numpy()
    if not set(np.unique(y)) == {0.0, 1.0}:
        raise ValueError("Fitting requires both factual outcomes")

    def loss(beta):
        eta = X @ beta
        loss_value = np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * (beta[1:] @ beta[1:])
        gradient = X.T @ (expit(eta) - y)
        gradient[1:] += beta[1:]
        return loss_value, gradient

    result = minimize(
        loss,
        np.zeros(3),
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None), (0, None), (0, None)],
        options={"ftol": 1e-14, "gtol": 1e-8},
    )
    if not result.success:
        raise ValueError(result.message)
    return dict(beta=result.x.tolist(), max_train_q=qmax, known=len(known), total=len(frame))


def probability(count, q, model):
    return expit(design(count, q, model["max_train_q"]) @ model["beta"])


def fee_search(thresholds, alpha, model, cap=laurent.MAX_TIP):
    physical = capacity_ceiling(thresholds)

    def predict(q):
        score = probability((thresholds <= q[:, None]).sum(axis=1), q, model)
        return np.minimum(score, physical)

    # -1 is an artificial infeasible endpoint, also covering a true minimum at zero.
    hi = np.full(len(thresholds), cap, dtype=np.int64)
    lo = np.full_like(hi, -1)
    feasible = predict(hi) >= alpha
    while np.any(hi - lo > 1):
        q = (lo + hi) // 2
        ok = predict(np.maximum(q, 0)) >= alpha
        hi = np.where(ok & (q >= 0), q, hi)
        lo = np.where(ok, lo, q)
    p = predict(hi)
    below = predict(np.maximum(hi - 1, 0))
    if np.any((hi > 0) & feasible & (below >= alpha)) or np.any((p >= alpha) != feasible):
        raise AssertionError("Invalid minimum calibrated bid")
    return hi, feasible, p


def calibration(frame):
    records = []
    bins = pd.cut(frame.p_cal, [0, 0.5, 0.8, 0.9, 0.95, 0.99, 1], include_lowest=True)
    for name, g in [("all", frame), *list(frame.groupby(bins, observed=True))]:
        known = g.dropna(subset=["y5"])
        record = dict(
            bin=str(name),
            n=len(g),
            known=len(known),
            empirical_low=g.y5.fillna(0).mean(),
            empirical_high=g.y5.fillna(1).mean(),
        )
        for col in ["p_raw", "p_cal"]:
            record[f"mean_{col}"] = g[col].mean()
            record[f"brier_{col}"] = ((known[col] - known.y5) ** 2).mean()
        records.append(record)
    return pd.DataFrame(records)


def run_role(role):
    model_path = OUT / "fit.json"
    model = json.loads(model_path.read_text())
    if model["protocol_sha256"] != hashfile(PROTOCOL):
        raise ValueError("Calibration protocol diverges from fit")
    actions, factual = [], []
    days = [VALIDATION_DAY] if role == "validation" else list(DAYS[-2:])
    start = time.monotonic()
    for day in days:
        with np.load(STUDY / "forecast" / f"thresholds_{day}.npz") as arrays:
            origins, thresholds = arrays["origin"], arrays["thresholds"]
        if thresholds.shape != (len(origins), laurent.DONORS) or np.any(np.diff(origins) <= 0):
            raise ValueError("Invalid structural threshold cache")
        rows = attach_queue(landmarks(day), origins, thresholds)
        rows["p_raw"] = rows.successes / laurent.DONORS
        physical = pd.Series(capacity_ceiling(thresholds), index=origins)
        rows["p_cal"] = np.minimum(
            probability(rows.successes, rows.q_wei, model), rows.parent_height.map(physical)
        )
        factual.append(rows)
        for alpha in laurent.ALPHAS:
            q, feasible, p = fee_search(thresholds, alpha, model)
            actions.append(
                pd.DataFrame(
                    dict(
                        parent_height=origins,
                        day=day,
                        alpha=alpha,
                        q_wei=q,
                        feasible=feasible,
                        p_pred=p,
                        raw_at_quote=(thresholds <= q[:, None]).mean(axis=1),
                    )
                )
            )
    action = pd.concat(actions, ignore_index=True)
    factual = pd.concat(factual, ignore_index=True)
    rule = action.merge(factual, on=["parent_height", "day", "q_wei"])
    at_price = []
    for alpha in laurent.ALPHAS:
        matched = rule.loc[rule.alpha.eq(alpha)]
        at_price.append(
            dict(
                alpha=alpha,
                fresh_hashes=len(factual),
                matches=len(matched),
                empirical_low=matched.y5.fillna(0).mean(),
                empirical_high=matched.y5.fillna(1).mean(),
                mean_pred=matched.p_pred.mean(),
            )
        )
    pd.DataFrame(at_price).to_csv(OUT / f"at_quote_{role}.csv", index=False)
    calibration(factual).to_csv(OUT / f"calibration_{role}.csv", index=False)
    factual.to_parquet(OUT / f"observed_{role}.parquet", index=False)
    dest = OUT / f"actions_{role}.parquet"
    action.to_parquet(dest.with_suffix(".tmp"), index=False)
    dest.with_suffix(".tmp").replace(dest)
    print(role, len(action), f"{time.monotonic() - start:.2f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "fit", "validation", "test"))
    parser.add_argument("--day", choices=TRAIN)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "train":
        for day in (args.day,) if args.day else TRAIN:
            train_day(day)
    elif args.stage == "fit":
        paths = [OUT / f"train_{day}.parquet" for day in TRAIN]
        frame = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        if set(frame.day) != set(TRAIN) or frame.tx_hash.duplicated().any():
            raise ValueError("Factual training sample is incomplete or repeated")
        model = fit(frame)
        model.update(
            protocol_sha256=hashfile(PROTOCOL), training={p.name: hashfile(p) for p in paths}
        )
        (OUT / "fit.json").write_text(json.dumps(model, indent=2) + "\n")
        print(model["beta"], model["known"], model["total"])
    else:
        run_role(args.stage)


if __name__ == "__main__":
    main()
