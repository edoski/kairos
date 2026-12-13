"""Full, two-regime Bellman. Prices, offers and values use wei per gas."""

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import csr_matrix
from scipy.special import expit, logit
from scipy.stats import t

from ..distributional_bellman import sequential
from ..distributional_bellman.capacity import load_fit
from ..paper_timing_cohort import load_paper_blocks
from ..paper_timing_policy import _next_fee

ROOT = Path(__file__).resolve().parents[4]
OUTPUT = ROOT / "outputs/control_exp/end_to_end"
PILOT = OUTPUT.parent / "mempool_pilot/2026-07-19"
SEQUENTIAL = OUTPUT.parent / "distributional_bellman"
FIRST_VALIDATION = 25_568_240
K = 5
L = 21_000


def read_config(path):
    return json.loads(path.read_text())


def parameters(penalty_k, fine_actions=False):
    cfg = read_config(PILOT / "phase7_5/configuration.json")
    penalty = cfg["penalties_wei"][str(penalty_k)]
    metadata = read_config(PILOT / "phase7_3/critical_kernel_metadata.json")
    penalties = list(cfg["penalties_wei"].values())
    tips = np.unique(
        np.r_[
            0,
            np.rint(np.geomspace(1, int(max(penalties)), 25 if fine_actions else 13)),
            metadata["priority_quantiles"],
            [1e3, 1e5, 1e6, 1e7, 1e8, 1e9],
            penalties,
        ].astype("i8")
    )
    tips = tips[tips <= penalty]
    if penalty_k == 4:
        np.testing.assert_array_equal(
            tips, cfg["fine_priority_grid_wei" if fine_actions else "priority_grid_wei"]
        )
    return penalty, tips


def price_grids(prices, spacing):
    """Fixed log lattice. Batch extrema select an allocation, never the positions of its nodes."""
    if np.min(prices) < 1:
        raise ValueError("base fees must be positive")
    lo = int(np.floor(np.log(np.min(prices)) / spacing)) - 1
    hi = int(np.ceil(np.log(np.max(prices)) / spacing)) + 1
    grids = []
    for _ in range(K):
        grid = np.unique(
            np.maximum(1, np.rint(np.exp(spacing * np.arange(lo, hi + 1)))).astype("i8")
        )
        grids.append(grid)
        # 0 and twice target bound all reachable headers, including integer rounding.
        lo = max(0, int(np.floor(np.log(max(1, grid[0] * 0.875 - 2)) / spacing)) - 1)
        hi = int(np.ceil(np.log(grid[-1] * 1.126 + 2) / spacing)) + 1
    return grids[::-1]


def values(wait, costs):
    active = np.minimum.accumulate(costs[..., ::-1], axis=-1)[..., ::-1]
    return np.concatenate([np.minimum(wait, active[..., 0])[..., None], active], axis=-1)


def choose_paths(scores, tips):
    """Costs are wait, followed by G(q). Row t is observed only after t prior failures."""
    if not np.all(np.isfinite(scores)):
        raise ValueError("Nonfinite decisions")
    paths = np.full(scores.shape[:2], -1, dtype="i8")
    previous = np.full(len(paths), -1)
    for d in range(K):
        costs = scores[:, d, 1:].astype(float, copy=True)
        costs[np.arange(len(tips))[None, :] < previous[:, None]] = np.inf
        choice = np.argmin(costs, axis=1)
        wait = (previous < 0) & (scores[:, d, 0] <= costs[np.arange(len(paths)), choice] + 1e-3)
        previous = np.where(wait, -1, choice)
        paths[:, d] = np.where(wait, -1, tips[choice])
    return paths


def observed(blocks, rows, key):
    return blocks[key].to_numpy()[rows]


def inclusion(q, base, x, xp, model):
    # q, base, x and xp are broadcastable arrays. The physical gas guard is applied on each edge.
    inputs = {"log_q": np.log1p(q), "base_wei": base, "x": x, "target_x": xp}
    logits = model["beta"][0]
    for key, coef, center, scale in zip(
        model["features"], model["beta"][1:], model["center"], model["scale"], strict=True
    ):
        logits = logits + coef * ((inputs[key] - center) / scale)
    return expit(logits)


def student_nodes(base, x, limit, pars, n):
    scaler = pars["scalers"]["True"]
    slope = pars["student"]["coef"]
    y = np.where(x == 0, 1e-6, np.where(x == 2, 1 - 1e-6, x / 2))
    loc = (
        slope[0]
        + slope[1] * (logit(y) - scaler["mean"][0]) / scaler["scale"][0]
        + slope[2] * (np.log(base / 1e9) - scaler["mean"][1]) / scaler["scale"][1]
    )
    shocks = t.ppf((np.arange(n) + 0.5) / n, df=pars["student"]["df"]) * pars["student"]["scale"]
    samples = expit(loc[..., None] + shocks) * 2
    xp = np.concatenate(
        (np.zeros_like(samples[..., :1]), samples, np.full_like(samples[..., :1], 2)), axis=-1
    )
    p0, p1 = pars["p0"], pars["p1"]
    weights = np.r_[p0, np.full(n, (1 - p0 - p1) / n), p1]
    gas = np.rint(xp[..., weights > 0] * limit / 2).astype("i8")
    return 2 * gas / limit, gas >= L, weights[weights > 0]


def ar_scores(base, fullness, limits, tips, penalty, model, fine, n_quantiles=None):
    pars = read_config(PILOT / "phase7_2/model_parameters.json")
    nx, ns = (33, 48) if fine else (17, 24)
    ns = n_quantiles or ns
    scores = np.empty((*base.shape, len(tips) + 1))
    xs = np.linspace(0, 2, nx)
    for limit in np.unique(limits):
        bs = price_grids(base[limits == limit], (1 / 64) if fine else (1 / 32))
        previous = None
        for k, grid in enumerate(bs, 1):
            b, x = np.meshgrid(grid, xs, indexing="ij")
            nxt = _next_fee(b, np.rint(x * limit / 2).astype("i8"), limit)
            xp, feasible, weights = student_nodes(b, x, limit, pars, ns)
            pi = feasible[..., None] * inclusion(
                tips, b[..., None, None], x[..., None, None], xp[..., None], model
            )
            if previous is None:
                wait = np.full_like(b, penalty, dtype=float)
                cont = penalty
            else:
                child = previous((np.broadcast_to(nxt[..., None], xp.shape), xp))
                wait = child[..., 0] @ weights
                cont = child[..., 1:]
            cost = pi * (nxt[..., None, None] + tips) + (1 - pi) * cont
            G = np.einsum("bxmq,m->bxq", cost, weights)
            previous = RegularGridInterpolator((grid, xs), values(wait, G), bounds_error=True)
            selected = limits[:, K - k] == limit
            if selected.any():
                action_table = RegularGridInterpolator(
                    (grid, xs), np.concatenate((wait[..., None], G), axis=-1)
                )
                scores[selected, K - k] = action_table(
                    (base[selected, K - k], fullness[selected, K - k])
                )
    return scores


def verified_sequential():
    selection = read_config(SEQUENTIAL / "selection.json")
    if selection["winner"]["name"] != "combination_64_price":
        raise ValueError("Unexpected frozen timing winner")
    path = SEQUENTIAL / "combination_64_price.pkl"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "9fb93fcdda95223f1d889ac6d7ba236fc9851d4e0ec58930cfe42da343889e1d":
        raise ValueError("Sequential transition file differs from freeze")
    with path.open("rb") as stream:
        model = pickle.load(stream)
    fit = load_fit(64)
    fit["library"] = dict(means=model["means"])
    if len(model["kernels"]) != 4 or any(
        k["prob"].shape != (128, 32, 128) for k in model["kernels"]
    ):
        raise ValueError("Unexpected price, forecast or gas bins")
    return model, fit


def linear_pair(grid, points):
    if np.any((points < grid[0]) | (points > grid[-1])):
        raise ValueError("Insufficient lattice for reachable prices")
    hi = np.clip(np.searchsorted(grid, points), 1, len(grid) - 1)
    weight = (points - grid[hi - 1]) / (grid[hi] - grid[hi - 1])
    return hi, weight


def seq_scores(prices, signals, model, tips, penalty, pi_fit, fine):
    """Integrate the frozen joint kernel on (forecast state, gas mark) for priority_log."""
    if pi_fit["features"] != ["log_q"]:
        raise ValueError("This state projection requires priority_log")
    band = np.searchsorted(model["price_cuts"], prices[:, 0])
    scores = np.empty((*prices.shape, len(tips) + 1))
    p = inclusion(tips, 0, 0, 0, pi_fit)
    for j in np.unique(band):
        kernel = model["kernels"][j]
        gas, limits = kernel["used"], kernel["limit"]
        mask = band == j
        state = sequential.states(
            signals[mask].reshape(-1, 2), kernel["cuts1"], kernel["cuts2"]
        ).reshape(-1, K)
        marks = [csr_matrix(kernel["prob"][:, m, :]) for m in range(len(gas))]
        physical = kernel["prob"][:, gas >= L, :].sum(axis=(1, 2))
        pi = physical[:, None] * p
        grids = price_grids(prices[mask], (1 / 64) if fine else (1 / 32))
        previous = None
        for k, grid in enumerate(grids, 1):
            # Indexed by (forecast state, immediately payable known next price, action).
            G = pi[:, None, :] * (grid[None, :, None] + tips)
            if previous is None:
                G += (1 - pi[:, None, :]) * penalty
                wait = np.full(G.shape[:2], penalty)
            else:
                wait = np.zeros(G.shape[:2])
                for used, limit, matrix in zip(gas, limits, marks, strict=True):
                    child_price = _next_fee(grid, used, limit)
                    ix, w = linear_pair(grids[k - 2], child_price)
                    child = (
                        previous[:, ix - 1, :] * (1 - w[None, :, None])
                        + previous[:, ix, :] * w[None, :, None]
                    )
                    expected = (matrix @ child.reshape(len(pi), -1)).reshape(child.shape)
                    wait += expected[..., 0]
                    G += expected[..., 1:] * (1 - (p if used >= L else 0))
            previous = values(wait, G)
            col = K - k
            ids, w = linear_pair(grid, prices[mask, col])
            table = np.concatenate((wait[..., None], G), axis=-1)
            scores[mask, col] = (
                table[state[:, col], ids - 1] * (1 - w[:, None])
                + table[state[:, col], ids] * w[:, None]
            )
    return scores


def policy_scores(
    blocks,
    rows,
    family,
    penalty_k=4,
    *,
    curve="priority_log",
    fine=False,
    fine_actions=False,
    n_quantiles=None,
):
    if len(rows) == 0:
        raise ValueError("Empty decision set")
    parent = np.asarray(rows)[:, None] + np.arange(K)
    height = observed(blocks, parent, "block_number")
    if height.min() < FIRST_VALIDATION or np.any(np.diff(height, axis=1) != 1):
        raise ValueError("Pre-calibration or nonconsecutive parent headers")
    support = observed(blocks, parent, "gas_limit")
    gas = observed(blocks, parent, "gas_used")
    base = observed(blocks, parent, "base_fee_per_gas")
    if int(base.max()) * int(support.max()) > np.iinfo("i8").max or np.any(gas > support):
        raise ValueError("Unsafe header arithmetic")
    model = read_config(PILOT / "phase7_3/critical_candidate_models.json")["models"][curve]
    M, tips = parameters(penalty_k, fine_actions)
    if family == "ar":
        scores = ar_scores(base, 2 * gas / support, support, tips, M, model, fine, n_quantiles)
    elif family == "sequential":
        market, fit = verified_sequential()
        distinct, position = np.unique(parent.ravel(), return_inverse=True)
        forecast = sequential.signals(blocks, distinct, fit)[position].reshape(*parent.shape, 2)
        if curve == "conditional_log":
            from .bellman_conditional import conditional_scores

            scores = conditional_scores(base, gas, support, forecast, market, tips, M, model, fine)
        else:
            scores = seq_scores(
                _next_fee(base, gas, support), forecast, market, tips, M, model, fine
            )
    else:
        raise ValueError(family)
    return scores, tips


def policy_paths(blocks, rows, family, penalty_k=4, **options):
    scores, tips = policy_scores(blocks, rows, family, penalty_k, **options)
    return choose_paths(scores, tips)


def path_frame(episodes, paths, family, penalty_k, curve):
    df = episodes.loc[episodes.index.repeat(K), ["parent_height", "split", "day"]].reset_index(
        drop=True
    )
    suffix = "" if curve == "priority_log" else "_conditional_log"
    df["policy"] = f"bellman_{family}{suffix}"
    df["penalty_k"] = penalty_k
    df["M_wei"] = parameters(penalty_k)[0]
    df["step"] = np.tile(np.arange(1, K + 1), len(episodes))
    df["q_wei"] = pd.Series(paths.ravel(), dtype="Int64").mask(paths.ravel() < 0)
    return df


def run(stage):
    import time

    import torch

    torch.set_num_threads(2)
    directory = OUTPUT / "bellman"
    directory.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_parquet(OUTPUT / "cohort/episodes.parquet")
    cohort = cohort[
        (cohort.split.isin(["validation", "test"])) & (cohort.parent_height >= FIRST_VALIDATION)
    ]
    blocks = load_paper_blocks(ROOT)
    pars = read_config(PILOT / "phase7_5/configuration.json")
    holdout = cohort[cohort.split == "validation"].copy()
    if stage == "pilot":
        samples = pars["origins"]
        rows = np.searchsorted(blocks.block_number, samples)
        records = []
        for family in ("ar", "sequential"):
            scores, tips = policy_scores(blocks, rows, family)
            paths = choose_paths(scores, tips)
            # Same inputs in isolation must produce identical action costs, including after updates.
            scores_first, _ = policy_scores(blocks, rows[:1], family)
            np.testing.assert_allclose(scores_first[0], scores[0], rtol=2e-8, atol=0.01)
            # Perturb future headers and check that all earlier action costs are unchanged.
            for depth in (0, 2):
                start, stop = rows[0] - 25, rows[0] + K
                altered = blocks.iloc[start:stop].copy().reset_index(drop=True)
                positions = np.arange(25 + depth + 1, len(altered))
                altered.loc[positions, "gas_used"] = (
                    altered.loc[positions, "gas_limit"] - altered.loc[positions, "gas_used"]
                )
                altered.loc[positions, "base_fee_per_gas"] *= 2
                changed, _ = policy_scores(altered, [25], family)
                np.testing.assert_allclose(
                    changed[0, : depth + 1], scores_first[0, : depth + 1], rtol=2e-8, atol=0.01
                )
            for i, h in enumerate(samples):
                records.append(
                    dict(
                        family=family,
                        parent_height=h,
                        q_wei=paths[i, 0],
                        value_wei=scores[i, 0].min(),
                    )
                )
        frame = pd.DataFrame(records)
        reference = pd.read_csv(PILOT / "phase7_5/policy_comparison.csv")
        selected = reference.query(
            "case == 'main' and market == 'student' and inclusion == 'priority_log' "
            "and zero_mode == 'fitted' and support_mode == 'extrapolate' "
            "and evaluation_model == 'priority_log'"
        ).set_index("origin")
        ar = frame.family == "ar"
        frame.loc[ar, "original_value_wei"] = (
            frame.loc[ar, "parent_height"].map(selected.bellman_value) * 1e9
        )
        frame.loc[ar, "original_q_wei"] = frame.loc[ar, "parent_height"].map(selected.first_q_wei)
        np.testing.assert_array_equal(frame.loc[ar, "q_wei"], frame.loc[ar, "original_q_wei"])
        frame["value_gap_wei"] = frame.value_wei - frame.original_value_wei
        if not (
            abs(frame.loc[ar, "value_gap_wei"]) < 0.005 * frame.loc[ar, "original_value_wei"]
        ).all():
            raise ArithmeticError("Pilot value differs from original by >0.5%")
        frame.to_csv(directory / "pilot.csv", index=False)
        return
    if stage == "convergence":
        records = []
        for family in ("ar", "sequential"):
            old, tips = policy_scores(blocks, holdout.paper_iloc, family)
            new, _ = policy_scores(blocks, holdout.paper_iloc, family, fine=True)
            coarse, fine = choose_paths(old, tips), choose_paths(new, tips)
            records.append(
                dict(
                    family=family,
                    origins=len(old),
                    changed_initial=int((coarse[:, 0] != fine[:, 0]).sum()),
                    changed_any=int(np.any(coarse != fine, axis=1).sum()),
                    mean_absolute_value_gap_wei=float(
                        abs(old[:, 0].min(axis=1) - new[:, 0].min(axis=1)).mean()
                    ),
                    max_absolute_value_gap_wei=float(
                        abs(old[:, 0].min(axis=1) - new[:, 0].min(axis=1)).max()
                    ),
                )
            )
            denser, fine_tips = policy_scores(
                blocks, holdout.paper_iloc, family, fine=True, fine_actions=True
            )
            denser_paths = choose_paths(denser, fine_tips)
            records[-1].update(
                fine_actions=len(fine_tips),
                changed_initial_fine_actions=int((denser_paths[:, 0] != coarse[:, 0]).sum()),
                changed_any_fine_actions=int(np.any(denser_paths != coarse, axis=1).sum()),
            )
        pd.DataFrame(records).to_csv(directory / "convergence.csv", index=False)
        # Student tails cross the physical threshold, a discontinuity of pi even for priority-log.
        obs = blocks.iloc[holdout.paper_iloc]
        b, limit, gas = (obs[c].to_numpy() for c in ("base_fee_per_gas", "gas_limit", "gas_used"))
        pars = read_config(PILOT / "phase7_2/model_parameters.json")
        raw = gas / limit
        z = np.where(raw == 0, 1e-6, np.where(raw == 1, 1 - 1e-6, raw))
        z = np.column_stack((logit(z), np.log(b / 1e9)))
        scaler = pars["scalers"]["True"]
        loc = (
            pars["student"]["coef"][0]
            + ((z - scaler["mean"]) / scaler["scale"]) @ pars["student"]["coef"][1:]
        )
        threshold = (logit((L - 0.5) / limit) - loc) / pars["student"]["scale"]
        exact = pars["p0"] + (1 - pars["p0"] - pars["p1"]) * t.cdf(
            threshold, df=pars["student"]["df"]
        )
        progress = []
        prev = None
        for ns in (24, 48, 96, 192):
            _, safe, w = student_nodes(b, 2 * raw, limit[:, None], pars, ns)
            numerical = (1 - safe) @ w
            score, tips = policy_scores(blocks, holdout.paper_iloc, "ar", fine=True, n_quantiles=ns)
            path = choose_paths(score, tips)
            progress.append(
                dict(
                    n=ns,
                    exact_mean_infeasible=float(exact.mean()),
                    integrated_mean_infeasible=float(numerical.mean()),
                    mean_absolute_probability_error=float(abs(exact - numerical).mean()),
                    mean_root_value_wei=float(score[:, 0].min(axis=1).mean()),
                    changed_initial_vs_previous=None
                    if prev is None
                    else int((prev[:, 0] != path[:, 0]).sum()),
                    changed_any_vs_previous=None
                    if prev is None
                    else int(np.any(prev != path, axis=1).sum()),
                )
            )
            prev = path
        pd.DataFrame(progress).to_csv(directory / "student_quadrature.csv", index=False)
        return
    if stage == "fine_actions":
        frames = []
        for split in ("validation", "test"):
            selected = cohort[cohort.split == split]
            for family in ("ar", "sequential"):
                start = time.monotonic()
                path = directory / f"{split}_{family}_fine_actions_4.parquet"
                scores, tips = policy_scores(
                    blocks, selected.paper_iloc, family, fine=True, fine_actions=True
                )
                frame = path_frame(selected, choose_paths(scores, tips), family, 4, "priority_log")
                frame["policy"] += "_fine_grid"
                frame.to_parquet(path, index=False)
                path.with_suffix(".json").write_text(
                    json.dumps(
                        dict(
                            seconds=time.monotonic() - start,
                            origins=len(selected),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        ),
                        indent=2,
                    )
                )
                frames.append(frame)
        pd.concat(frames, ignore_index=True).to_parquet(
            OUTPUT / "bellman_fine_grid.parquet", index=False
        )
        return
    if stage == "conditional":
        for split in ("validation", "test"):
            selected = cohort[cohort.split == split]
            start = time.monotonic()
            paths = policy_paths(blocks, selected.paper_iloc, "sequential", curve="conditional_log")
            frame = path_frame(selected, paths, "sequential", 4, "conditional_log")
            path = directory / f"{split}_sequential_conditional_log_4.parquet"
            frame.to_parquet(path, index=False)
            path.with_suffix(".json").write_text(
                json.dumps(
                    dict(
                        seconds=time.monotonic() - start,
                        origins=len(selected),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    ),
                    indent=2,
                )
            )
        return
    if stage == "combine":
        inputs = [
            directory / f"{split}_{family}_{curve}_{k}.parquet"
            for split in ("validation", "test")
            for family, curve, k in (*variants(), ("sequential", "conditional_log", 4))
        ]
        pd.concat([pd.read_parquet(p) for p in inputs], ignore_index=True).to_parquet(
            OUTPUT / "bellman_paths.parquet", index=False
        )
        return
    selected = cohort[cohort.split == stage].copy()
    if selected.empty:
        raise ValueError(f"No episodes for {stage}")
    for family, curve, k in variants():
        start = time.monotonic()
        path = directory / f"{stage}_{family}_{curve}_{k}.parquet"
        paths = policy_paths(blocks, selected.paper_iloc, family, penalty_k=k, curve=curve)
        frame = path_frame(selected, paths, family, k, curve)
        temp = path.with_suffix(".tmp")
        frame.to_parquet(temp, index=False)
        temp.replace(path)
        seconds = time.monotonic() - start
        (path.with_suffix(".json")).write_text(
            json.dumps(
                dict(
                    seconds=seconds,
                    origins=len(selected),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                ),
                indent=2,
            )
        )
        print(path.name, len(selected), round(seconds, 2), flush=True)


def variants():
    return [(family, "priority_log", k) for k in (4, 3, 5) for family in ("ar", "sequential")] + [
        ("ar", "conditional_log", 4)
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "pilot",
            "validation",
            "test",
            "convergence",
            "conditional",
            "fine_actions",
            "combine",
        ),
    )
    run(parser.parse_args().stage)
