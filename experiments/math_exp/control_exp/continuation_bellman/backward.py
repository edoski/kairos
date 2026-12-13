"""Finite-horizon Bellman regressions on contiguous observed parent headers.

``price[t]`` is the fee already known at parent t for its child, in wei/gas.
All five opportunities starting at t therefore have prices price[t:t+5].
"""

from dataclasses import dataclass, field

import numpy as np

FOLDS = (0, 0.025, 0.05, 0.10, 0.20, 0.40, 0.65, 0.82, 1)
MWEI = 1_000_000.0


@dataclass
class Policy:
    models: dict
    target: str
    audit: list = field(default_factory=list)


def stop_now(price, continuation):
    """Send on a tie, using the previously frozen kernel's roundoff convention."""
    return price <= continuation + 16 * np.finfo(float).eps * np.maximum(price, continuation)


def encode_target(outcome, price, target):
    price = np.asarray(price, dtype=np.float64)
    if target == "ratio":
        return (outcome - price) / price
    if target == "gap":
        return (outcome - price) / MWEI
    if target == "absolute":
        return np.asarray(outcome, dtype=np.float64) / MWEI
    raise ValueError(f"Unknown target {target}")


def predict_q(policy, X, price, k):
    if not 2 <= k <= 5:
        raise ValueError("Continuation exists for 2..5 opportunities")
    pred = np.asarray(policy.models[k].predict(X), dtype=np.float64).reshape(-1)
    if len(pred) != len(price) or not np.isfinite(pred).all():
        raise ValueError("Invalid continuation prediction")
    if policy.target == "ratio":
        return price + price * pred
    if policy.target == "gap":
        return price + MWEI * pred
    if policy.target == "absolute":
        return MWEI * pred
    raise ValueError(f"Unknown target {policy.target}")


def _index(rows):
    # Contiguous cohorts take a view; scientific controls can use disjoint episodes.
    if len(rows) and rows[-1] - rows[0] + 1 == len(rows) and np.all(np.diff(rows) == 1):
        return slice(int(rows[0]), int(rows[-1] + 1))
    return rows


def q_path(policy, X, price, origins):
    """All four hypothetical continuations on the replay path, ordered k=5..2."""
    origins = np.asarray(origins)
    out = np.empty((len(origins), 4))
    for step in range(4):
        i = _index(origins + step)
        out[:, step] = predict_q(policy, X[i], price[i], 5 - step)
    return out


def replay(policy, X, price, origins, horizon=5):
    """Stop-offset (one-based); policies on later parents see only their own X."""
    if not 1 <= horizon <= 5:
        raise ValueError("Horizon must be 1..5")
    origins = np.asarray(origins)
    offsets = np.full(len(origins), horizon, dtype=np.uint8)
    for step in range(horizon - 1):
        live = np.flatnonzero(offsets == horizon)
        if not len(live):
            break
        i = _index(origins[live] + step)
        q = predict_q(policy, X[i], price[i], horizon - step)
        offsets[live[stop_now(price[i], q)]] = step + 1
    return offsets


def continuation_targets(policy, X, price, origins, k, estimator):
    """Holdout Y in wei/gas, for a compulsory first wait and k total opportunities."""
    if not 2 <= k <= 5 or estimator not in ("fvi", "lsmc"):
        raise ValueError("Expected k=2..5 and fvi or lsmc")
    next_rows = np.asarray(origins) + 1
    i = _index(next_rows)
    if k == 2:
        return price[i]
    if estimator == "fvi":
        return np.minimum(price[i], predict_q(policy, X[i], price[i], k - 1))
    offsets = replay(policy, X, price, next_rows, k - 1)
    return price[next_rows + offsets - 1]


def _oof_targets(policy, X, price, origins, estimator):
    """Generate every available backward label under the *same* frozen prefix policy."""
    max_k = min(4, max(policy.models, default=1))
    if max_k < 2:
        return
    if origins[-1] - origins[0] + 1 != len(origins) or estimator == "fvi":
        for k in range(2, max_k + 1):
            yield k + 1, continuation_targets(policy, X, price, origins, k + 1, estimator)
        return
    # R_k(i) takes price[i] on send, otherwise R_{k-1}(i+1). Overlapping
    # contiguous episodes share one prediction per head and observed parent.
    start = int(origins[0] + 1)
    end = int(origins[-1] + max_k + 1)
    realized = price[start:end]
    for k in range(2, max_k + 1):
        end -= 1
        p = price[start:end]
        q = predict_q(policy, X[start:end], p, k)
        realized = np.where(stop_now(p, q), p, realized[1:])
        yield k + 1, realized[: len(origins)]


def _weights(price, weight):
    if weight == "uniform":
        return None
    if weight not in ("price", "price2"):
        raise ValueError(f"Unknown weight {weight}")
    w = price.astype(np.float64) / price.mean()
    if weight == "price2":
        w *= w
        w /= w.mean()
    return w


def fit_policy(
    X,
    price,
    origins,
    fit_head,
    *,
    estimator="fvi",
    target="ratio",
    crossfit=True,
    folds=FOLDS,
    purge=25,
    weight="uniform",
    callback=None,
):
    """Fit all four heads, with matched origin support for the simple-fit control.

    ``callback(prefix_policy, heldout_origins)`` scores complete chronological
    prefix policies. The final model uses all eligible training labels. Early
    burn-in only limits the *recursive* targets available at each horizon.
    The purge counts parent rows (including non-origin rows), not examples.
    """
    X, price, origins = np.asarray(X), np.asarray(price), np.asarray(origins)
    if (
        X.ndim != 2
        or price.ndim != 1
        or len(X) != len(price)
        or not np.isfinite(price).all()
        or np.any(price <= 0)
        or origins.ndim != 1
        or origins.dtype.kind not in "iu"
        or not len(origins)
        or origins[0] < 0
        or origins[-1] + 4 >= len(price)
        or np.any(np.diff(origins) <= 0)
    ):
        raise ValueError(
            "Check contiguous feature/price arrays, sorted origins and four successors"
        )
    if estimator not in ("fvi", "lsmc") or target not in ("ratio", "gap", "absolute"):
        raise ValueError("Unknown estimator or target encoding")
    if weight not in ("uniform", "price", "price2") or purge < 4:
        raise ValueError("Unknown weights or insufficient horizon purge")
    bounds = np.floor(np.asarray(folds) * len(origins)).astype(int)
    if (
        len(bounds) < 6
        or bounds[0] != 0
        or bounds[-1] != len(origins)
        or np.any(np.diff(bounds) <= 0)
    ):
        raise ValueError("Need at least five nonempty chronological segments spanning the cohort")
    # Full target arrays hold only training labels, in original wei/gas.
    labels = {k: np.full(len(origins), np.nan) for k in (3, 4, 5)} if crossfit else {}
    audit = []

    def fit_prefix(end, fold):
        policy = Policy({}, target)
        for k in range(2, 6):
            start = bounds[k - 2]
            if end <= start:
                break
            rows = origins[start:end]
            i = _index(rows)
            if crossfit and k > 2:
                y = labels[k][start:end]
                if not np.isfinite(y).all():
                    raise ValueError(
                        "OOF targets missing: increase the initial folds relative to purge"
                    )
            else:
                y = continuation_targets(policy, X, price, rows, k, estimator)
            p = price[i]
            kwargs = {}
            if k > 2 and getattr(fit_head, "multitask", False):
                kwargs["aux_y"] = encode_target(price[rows + 1], p, target)
            policy.models[k] = fit_head(
                X[i], encode_target(y, p, target), _weights(p, weight), k, **kwargs
            )
            audit.append(dict(fold=fold, k=k, first=int(rows[0]), last=int(rows[-1]), n=len(rows)))
        return policy

    for fold in range(1, len(bounds) - 1):
        start, end = bounds[fold : fold + 2]
        rows = origins[start:end]
        if not crossfit and (callback is None or fold < 4):
            continue
        training_end = int(np.searchsorted(origins, int(rows[0]) - purge, side="left"))
        policy = fit_prefix(training_end, int(fold))
        if crossfit:
            for k, y in _oof_targets(policy, X, price, rows, estimator):
                labels[k][start:end] = y
        if callback is not None and 5 in policy.models:
            callback(policy, rows)
    policy = fit_prefix(len(origins), "full")
    policy.audit = audit
    return policy
