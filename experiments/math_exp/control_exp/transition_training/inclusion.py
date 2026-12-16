"""One-step factual ablation. Only the decision law at observed cutoffs can change."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from ..e2e_validation.survival import LANDMARKS, Q
from ..end_to_end import bellman

L2 = 0.05
MODELS = ("log", "intercept", "state")


def _sample(origins, penalty):
    """The July archive already removes sender/nonce overlap across its original roles."""
    if len(origins) < 2 or np.any(np.diff(origins) <= 0):
        raise ValueError("Expected ordered unique parents for the temporal halves")
    data = pd.read_parquet(
        bellman.ROOT / LANDMARKS,
        columns=["parent_height", "group", "population", "q_wei", "y", "day"],
        filters=[
            ("parent_height", ">=", int(origins[0])),
            ("parent_height", "<=", int(origins[-1])),
            ("common_economic_origin", "==", True),
            ("wide_cap", "==", True),
            ("q_wei", ">=", 0),
            ("q_wei", "<=", int(penalty)),
        ],
    )
    data = data[data.parent_height.isin(origins) & data.y.notna()].copy()
    if data.empty or not data.y.isin([0, 1]).all() or data.group.isna().any():
        raise ValueError("Missing or invalid one-step labels")
    data["half"] = np.where(data.parent_height < origins[len(origins) // 2], "half_1", "half_2")
    data["tip_band"] = np.searchsorted(Q, data.q_wei.to_numpy("int64"))
    return data


def _features(blocks, parents):
    rows = blocks.loc[parents]
    return np.column_stack((rows.x, np.log(rows.next_base_wei)))


def _design(x, params):
    return np.column_stack((np.ones(len(x)), (x - params["center"]) / params["scale"]))


def _coefficients(x, z, y):
    def objective(w):
        logits = z + x @ w
        nll = np.mean(np.logaddexp(0, logits) - y * logits)
        grad = x.T @ (expit(logits) - y) / len(y)
        return nll + L2 * (w @ w) / 2, grad + L2 * w

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS", tol=1e-8)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.tolist()


def _logits(q, curve):
    if curve["features"] != ["log_q"]:
        raise ValueError("Expected the frozen log-priority curve")
    return logit(bellman.inclusion(q, 0, 0, 0, curve))


def _report(out, blocks, data, curve, params, split):
    x = _design(_features(blocks, data.parent_height), params)
    z = _logits(data.q_wei.to_numpy("int64"), curve)
    data = data.assign(
        log=expit(z),
        intercept=expit(z + params["intercept"][0]),
        state=expit(z + x @ params["state"]),
    )
    records = []
    for period, frame in [("all", data), *data.groupby("half"), *data.groupby("day")]:
        for population, part in [("all", frame), *frame.groupby("population")]:
            for model in MODELS:
                p, y = part[model].to_numpy(), part.y.to_numpy()
                bins = np.minimum((10 * p).astype(int), 9)
                records.append(
                    dict(
                        period=period,
                        population=population,
                        model=model,
                        n=len(y),
                        parents=part.parent_height.nunique(),
                        groups=part.group.nunique(),
                        predicted=p.mean(),
                        observed=y.mean(),
                        brier=np.mean((p - y) ** 2),
                        abs_bias=abs((p - y).mean()),
                        ece=np.abs(np.bincount(bins, weights=p - y)).sum() / len(y),
                    )
                )
    table = pd.DataFrame(records)
    table.to_csv(out / f"inclusion_{split}.csv", index=False)
    support = data.groupby(["population", "tip_band"]).agg(
        n=("y", "size"),
        parents=("parent_height", "nunique"),
        groups=("group", "nunique"),
        min_q=("q_wei", "min"),
        max_q=("q_wei", "max"),
        observed=("y", "mean"),
        **{model: (model, "mean") for model in MODELS},
    )
    support.to_csv(out / f"inclusion_support_{split}.csv")
    return table


def _stable(table):
    for half in ("half_1", "half_2"):
        scores = table[(table.period == half) & (table.population == "all")].set_index("model")
        if scores.empty or not (
            scores.at["state", "brier"] < min(scores.at[m, "brier"] for m in ("log", "intercept"))
            and scores.at["state", "abs_bias"] <= scores.at["log", "abs_bias"]
        ):
            return False
    return True


def fit(out, blocks, train, valid, curve):
    if max(train) >= min(valid):
        raise ValueError("Overlapping train/validation")
    penalty, _ = bellman.parameters(4)
    data, hold = _sample(train, penalty), _sample(valid, penalty)
    overlap = hold.group.isin(data.group)
    hold = hold[~overlap]
    if hold.empty:
        raise ValueError("No validation groups after removing overlap")
    x = _features(blocks, data.parent_height)
    scale = x.std(axis=0)
    params = dict(
        features=["x", "log_next_base_wei"],
        center=x.mean(axis=0).tolist(),
        scale=np.where(scale > 0, scale, 1).tolist(),
        l2=L2,
        penalty=penalty,
        removed_validation_rows=int(overlap.sum()),
        last_validation_parent=int(valid[-1]),
    )
    design = _design(x, params)
    z = _logits(data.q_wei.to_numpy("int64"), curve)
    for model, cols in (("intercept", 1), ("state", 3)):
        params[model] = _coefficients(design[:, :cols], z, data.y.to_numpy())
    _report(out, blocks, data, curve, params, "train")
    params["stable"] = _stable(_report(out, blocks, hold, curve, params, "validation"))
    (out / "inclusion_fit.json").write_text(json.dumps(params, indent=2, allow_nan=False) + "\n")
    return params


def diagnose(out, blocks, origins, curve, fit, split):
    if split != "test" or min(origins) <= fit["last_validation_parent"]:
        raise ValueError("Expected later test parents")
    return _report(out, blocks, _sample(origins, fit["penalty"]), curve, fit, split)


def adjust(scores, fees, tips, blocks, origins, curve, fit):
    """All marks must be gas-eligible. Unobserved continuation states retain priority_log."""
    parents = origins[:, None] + np.arange(bellman.K)
    flat = parents.ravel()
    np.testing.assert_array_equal(blocks.loc[flat, "next_base_wei"], fees.ravel())
    shift = (_design(_features(blocks, flat), fit) @ fit["state"]).reshape(parents.shape)
    z = _logits(tips, curve)
    p = expit(z)
    adjusted = scores.astype(float, copy=True)
    # Q = p * fee + (1-p) * C. Only p changes at this observed parent, C is unchanged.
    diff = expit(z + shift[..., None]) - p
    adjusted[..., 1:] += diff * (fees[..., None] + tips - scores[..., 1:]) / (1 - p)
    return adjusted
