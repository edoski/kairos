"""Training-only state partitions and deterministic marked transition kernels."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .combination import immediate
from .sequential import diagnostics, integer_wait, policy_tables

THIRD = {"slope": 2, "dispersion": 3, "volatility": 4, "change": 5, "lag": 6, "curvature": 7}
DEFAULT = dict(
    n1=32,
    n2=4,
    third=None,
    n3=1,
    partition="quantile",
    price_quantiles=[0.25, 0.5, 0.75],
    gas_bins=32,
    gas_partition="uniform",
    smooth=0,
    price_pool=0,
    soft=False,
    seed=2026,
)


def _coords(x, partition):
    return (x[:, partition["columns"]] - partition["loc"]) / partition["scale"]


def _grid(x, partition):
    group = np.searchsorted(partition["cuts1"], x[:, 0])
    state = group * partition["n2"]
    for i, cut in enumerate(partition["cuts2"]):
        mask = group == i
        state[mask] += np.searchsorted(cut, x[mask, 1])
    if partition["n3"] > 1:
        group, state = state, state * partition["n3"]
        for i, cut in enumerate(partition["cuts3"]):
            mask = group == i
            state[mask] += np.searchsorted(cut, x[mask, partition["columns"][-1]])
    return state


def encode(x, partition):
    if partition["kind"] == "cluster":
        return cKDTree(partition["centres"]).query(_coords(x, partition))[1]
    return partition["mapping"][_grid(x, partition)]


def _cuts(x, group, size, bins):
    if bins == 1:
        return np.empty((size, 0))
    q = np.arange(1, bins) / bins
    fallback = np.quantile(x, q)
    return np.stack(
        [np.quantile(x[group == j], q) if np.any(group == j) else fallback for j in range(size)]
    )


def _partition(x, spec):
    n1, n2, n3 = (spec[k] for k in ("n1", "n2", "n3"))
    columns = [0, 1] + ([] if spec["third"] is None else [THIRD[spec["third"]]])
    loc, scale = x[:, columns].mean(axis=0), x[:, columns].std(axis=0)
    part = dict(
        kind=spec["partition"],
        columns=columns,
        loc=loc,
        scale=np.where(scale > 0, scale, 1),
        n2=n2,
        n3=n3,
    )
    coords = _coords(x, part)
    if part["kind"] == "cluster":
        # Seeded Lloyd fit on all training sources. Empty centres are removed together with ties.
        rng = np.random.default_rng(spec["seed"])
        centres = np.unique(coords[rng.choice(len(x), n1 * n2 * n3, replace=False)], axis=0)
        for _ in range(30):
            group = cKDTree(centres).query(coords)[1]
            count = np.bincount(group, minlength=len(centres))
            sums = np.column_stack(
                [np.bincount(group, weights=c, minlength=len(centres)) for c in coords.T]
            )
            updated = sums[count > 0] / count[count > 0, None]
            if updated.shape == centres.shape and np.max(np.abs(updated - centres)) < 1e-4:
                centres = updated
                break
            centres = updated
        group = cKDTree(centres).query(coords)[1]
        part["centres"] = centres[np.unique(group)]
        return part
    part["cuts1"] = np.quantile(x[:, 0], np.arange(1, n1) / n1)
    group = np.searchsorted(part["cuts1"], x[:, 0])
    part["cuts2"] = _cuts(x[:, 1], group, n1, n2)
    if n3 > 1:
        part["n3"] = 1
        group = _grid(x, part)
        part["n3"] = n3
        part["cuts3"] = _cuts(x[:, columns[-1]], group, n1 * n2, n3)
    group = _grid(x, part)
    observed, labels, counts = np.unique(group, return_inverse=True, return_counts=True)
    # Tied empirical quantiles can leave cells empty. Use the closest occupied ordinal cell.
    all_cells = np.array(np.unravel_index(np.arange(n1 * n2 * n3), (n1, n2, n3))).T / [n1, n2, n3]
    part["mapping"] = cKDTree(all_cells[observed]).query(all_cells)[1]
    part["centres"] = np.column_stack([np.bincount(labels, weights=c) / counts for c in coords.T])
    return part


def _headers(used, limit, spec):
    full = 2 * (used / limit)
    frac = (used - limit // 2) / (limit // 2)
    n = spec["gas_bins"]
    if spec["gas_partition"] == "quantile":
        edges = np.unique(np.quantile(full, np.arange(1, n) / n))
        edges = edges[(edges > 0) & (edges < 2)]
    else:
        edges = 2 * np.arange(1, n) / n
    code = np.searchsorted(edges, full, side="right")
    index = []
    groups = np.unique(code)
    mixed = spec["gas_partition"] == "joint_mean"
    for m in groups:
        rows = np.flatnonzero(code == m)
        if mixed:
            index.extend((rows[frac[rows].argmin()], rows[frac[rows].argmax()]))
        else:
            index.append(rows[np.abs(full[rows] - full[rows].mean()).argmin()])
    # A bin absent within the training band may occur in its cross-regime pooling sample.
    mapping = np.abs(np.arange(len(edges) + 1)[:, None] - groups).argmin(axis=1)
    return dict(edges=edges, mapping=mapping, mixed=mixed, used=used[index], limit=limit[index])


def _marks(used, limit, header):
    full = 2 * (used / limit)
    code = header["mapping"][np.searchsorted(header["edges"], full, side="right")]
    gas, lim = header["used"], header["limit"]
    frac = (used - limit // 2) / (limit // 2)
    reps = (gas - lim // 2) / (lim // 2)
    if not header["mixed"]:
        return code, None, reps[code] - frac
    code = code * 2
    low, high = reps[code], reps[code + 1]
    right = np.divide(frac - low, high - low, out=np.zeros_like(frac), where=high > low).clip(0, 1)
    return code, right, low + (high - low) * right - frac


def _counts(x, next_x, gas, limit, part, header, soft):
    label = encode(x, part)
    successor = encode(next_x, part)
    centres = part["centres"]
    n = len(centres)
    raw_count = np.bincount(label, minlength=n)
    mark, right, error = _marks(gas, limit, header)
    m = len(header["used"])
    shape = n * m * n
    joint = np.zeros(shape)
    if soft and n > 1:
        tree = cKDTree(centres)
        width = max(np.median(tree.query(centres, k=2)[0][:, 1]), 1e-12)
        dist, neighbours = tree.query(_coords(x, part), k=min(4, n))
        weights = np.exp(-0.5 * (dist**2 - dist[:, [0]] ** 2) / width**2)
        weights /= weights.sum(axis=1, keepdims=True)
    else:
        neighbours, weights = label[:, None], np.ones((len(label), 1))
    squares = np.zeros(n)
    for source, weight in zip(neighbours.T, weights.T, strict=True):
        cells = (source * m + mark) * n + successor
        if right is None:
            joint += np.bincount(cells, weights=weight, minlength=shape)
        else:
            joint += np.bincount(cells, weights=weight * (1 - right), minlength=shape)
            joint += np.bincount(cells + n, weights=weight * right, minlength=shape)
        squares += np.bincount(source, weights=weight**2, minlength=n)
    return joint.reshape(n, m, n), raw_count, squares, error


def fit_model(blocks, rows, x, spec=None):
    spec = {**DEFAULT, **(spec or {})}
    q = np.asarray(spec["price_quantiles"])
    if (
        not len(rows)
        or np.any(np.diff(rows) != 1)
        or len(x) != len(rows) + 1
        or not np.isfinite(x).all()
        or np.any((q <= 0) | (q >= 1))
        or np.any(np.diff(q) <= 0)
        or min(spec["n1"], spec["n2"], spec["n3"], spec["gas_bins"]) < 1
        or min(spec["price_pool"], spec["smooth"]) < 0
        or spec["partition"] not in ("cluster", "quantile")
        or spec["gas_partition"] not in ("uniform", "quantile", "joint_mean")
        or spec["third"] not in (None, *THIRD)
        or (spec["n3"] > 1 and spec["third"] is None)
    ):
        raise ValueError("Invalid training transition cohort or kernel specification")
    fees = immediate(blocks, rows)
    cuts = np.unique(np.quantile(fees, q)) if len(q) else np.array([])
    cuts = cuts[(cuts >= fees.min()) & (cuts < fees.max())]
    band = np.searchsorted(cuts, fees)
    used, limit = (blocks[c].to_numpy()[rows + 1] for c in ("gas_used", "gas_limit"))
    if np.any(limit < 2) or np.any((used < 0) | (used > limit)):
        raise ValueError("Invalid successor header")
    models = []
    for b in range(len(cuts) + 1):
        idx = np.flatnonzero(band == b)
        part = _partition(x[idx], spec)
        header = _headers(used[idx], limit[idx], spec)
        joint, counts, squares, error = _counts(
            x[idx], x[idx + 1], used[idx], limit[idx], part, header, spec["soft"]
        )
        n = len(counts)
        total = joint.sum(axis=(1, 2))
        if np.any(counts == 0) or np.any(total <= 0):
            raise ValueError("Empty source in fitted partition")
        support = dict(
            n_train=len(idx),
            states=n,
            min_count=counts.min(),
            median_count=np.median(counts),
            max_count=counts.max(),
            min_effective=(total**2 / squares).min(),
            median_effective=np.median(total**2 / squares),
            occupied_joint=np.count_nonzero(joint),
            joint_cells=joint.size,
            header_bias_factor=error.mean() / 8,
            header_mae_factor=np.abs(error).mean() / 8,
        )
        if spec["smooth"] and n > 1:
            dist, neighbour = cKDTree(part["centres"]).query(part["centres"], k=min(5, n))
            for i in range(n):
                valid = neighbour[i] != i
                donors, distance = neighbour[i, valid], dist[i, valid]
                weights = 1 / np.maximum(distance, 1e-12)
                prior = np.einsum(
                    "j,jma->ma", weights / weights.sum() / total[donors], joint[donors]
                )
                # Store separately to keep the priors independent of iteration order.
                if i == 0:
                    priors = np.empty_like(joint)
                priors[i] = prior
            joint += spec["smooth"] * priors
        if spec["price_pool"] and len(cuts):
            rest = np.flatnonzero(band != b)
            extra = _counts(x[rest], x[rest + 1], used[rest], limit[rest], part, header, False)[0]
            extra_total = extra.sum(axis=(1, 2))
            extra /= np.maximum(1, extra_total)[:, None, None]
            joint += spec["price_pool"] * extra
        joint /= joint.sum(axis=(1, 2), keepdims=True)
        np.testing.assert_allclose(joint.sum(axis=(1, 2)), 1, rtol=0, atol=2e-13)
        models.append(
            dict(
                partition=part,
                prob=joint,
                used=header["used"],
                limit=header["limit"],
                counts=counts,
                support=support,
            )
        )
    return dict(spec=spec, price_cuts=cuts, kernels=models)


def support_summary(model):
    return pd.DataFrame(
        [dict(price_group=b, **k["support"]) for b, k in enumerate(model["kernels"])]
    )


def replay_model(blocks, rows, x, model):
    if not len(rows) or np.any(np.diff(rows) != 1) or len(x) != len(rows) + 3:
        raise ValueError("Replay needs a contiguous cohort and three later observable states")
    price = immediate(blocks, np.arange(rows[0], rows[-1] + 4))
    band = np.searchsorted(model["price_cuts"], price[: len(rows)])
    offset = np.full(len(rows), 5, dtype=np.uint8)
    root = np.empty(len(rows))
    margin = np.empty(len(rows))
    bound = np.empty(len(rows))
    uncertain = np.zeros(len(rows), dtype=np.uint8)
    for b, kernel in enumerate(model["kernels"]):
        origins = np.flatnonzero(band == b)
        if not len(origins):
            continue
        state = encode(x, kernel["partition"])
        waits, factor = policy_tables(kernel)
        exact = integer_wait(kernel)
        live = origins
        for d in range(4):
            if not len(live):
                break
            idx = live + d
            fee, s, k = price[idx], state[idx], 5 - d
            wait = fee * waits[k - 1][s]
            error = sum(factor**j for j in range(k - 1)) + fee * 1e-12
            near = np.flatnonzero(np.abs(wait - fee) <= error)
            for i in near:
                wait[i] = exact(k, int(fee[i]))[s[i]]
            uncertain[live[near]] += 1
            error[near] = 0
            send = fee <= wait + 16 * np.finfo(float).eps * np.maximum(wait, fee)
            if d == 0:
                root[live] = np.minimum(fee, wait)
                margin[live] = wait - fee
                bound[live] = error
            offset[live[send]] = d + 1
            live = live[~send]
    return pd.DataFrame(
        dict(
            parent_height=blocks.block_number.to_numpy()[rows],
            offset=offset,
            expected_wei=root,
            root_margin_wei=margin,
            root_bound_wei=bound,
            integer_fallbacks=uncertain,
        )
    )


def forecast_model(blocks, rows, x, model):
    from ..paper_ml_features import future_fullness

    fees = immediate(blocks, rows)
    actual = future_fullness(blocks, rows)
    band = np.searchsorted(model["price_cuts"], fees)
    forecasts, dependence = [], []
    for b, kernel in enumerate(model["kernels"]):
        idx = np.flatnonzero(band == b)
        if len(idx):
            state = encode(x[idx], kernel["partition"])
            # Quantiles require marks sorted by fullness (odd gas limits may break endpoint ties).
            order = np.argsort(kernel["used"] / kernel["limit"], kind="stable")
            ordered = dict(
                prob=kernel["prob"][:, order, :],
                used=kernel["used"][order],
                limit=kernel["limit"][order],
            )
            table, lag = diagnostics(ordered, state, actual[idx])
            forecasts.append(table.assign(price_group=b, n=len(idx)))
            dependence.append(lag.assign(price_group=b, n=len(idx)))
    return pd.concat(forecasts, ignore_index=True), pd.concat(dependence, ignore_index=True)
