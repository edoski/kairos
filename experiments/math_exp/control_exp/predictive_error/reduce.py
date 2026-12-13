"""Recompute all metrics from per-origin evidence without loading or fitting any model."""

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from ..paper_ml_paths import GRID
from ..paper_timing_ml import digest
from ..stopping_metrics import _draw_counts
from ..temporal_bellman.encoders import observed_variograms
from .audit import DEST, OUTPUT, RESULTS
from .evaluate import MODELS
from .train import ARMS, SPLITS

PAIRS = (
    ("base", "first"),
    ("tcn", "base"),
    ("activity", "tcn"),
    ("activity", "base"),
    ("tcn", "first"),
    ("activity", "first"),
)


class Days:
    def __init__(self, ts):
        self.days, self.ids = np.unique(ts // 86400, return_inverse=True)
        assert np.all(np.diff(self.days) == 1)
        self.draws = {s: _draw_counts(len(self.days), s, 5000, 2026) for s in (1, 3)}

    def interval(self, values, mask=None, span=3):
        ids = self.ids if mask is None else self.ids[mask]
        x = values if mask is None else values[mask]
        if not len(x):
            return np.nan, np.nan, np.nan
        draws = self.draws[span]
        counts = np.bincount(ids, minlength=len(self.days))
        total = np.bincount(ids, weights=x, minlength=len(self.days))
        sizes = draws @ counts
        keep = sizes > 0
        lo, hi = np.quantile((draws @ total)[keep] / sizes[keep], [0.025, 0.975])
        return total.sum() / counts.sum(), lo, hi


def crps(law, marks, state, y):
    # E|Z-y| - E|Z-Z'|/2 for independent draws from a finite marginal.
    half = (law * marks * (2 * law.cumsum(1) - 1 - law)).sum(1)
    result = np.empty(len(y))
    for i in range(0, len(y), 8192):
        sl = slice(i, i + 8192)
        s = state[sl]
        result[sl] = (law[s] * np.abs(marks[s] - y[sl, None])).sum(1) - half[s]
    return result


def predictions(data, arm):
    y = data["y"]
    if arm == "persistence":
        x = np.broadcast_to(data["x"][:, None], y.shape)
        return x, (x <= 1).astype(float), np.abs(x - y), np.zeros((len(x), 6))
    law, marks, s, vs = [data[f"{arm}_{key}"] for key in ("law", "marks", "state", "vs")]
    mu = np.einsum("ihm,im->ih", law, marks)[s]
    p = np.einsum("ihm,im->ih", law, marks <= 1)[s].clip(0, 1)
    score = np.column_stack([crps(law[:, h], marks, s, y[:, h]) for h in range(4)])
    assert np.min(score) > -1e-10
    return mu, p, score, vs[s]


def forecasts(data, days, tables):
    y = data["y"]
    observed = observed_variograms(y)
    metrics = {}
    for arm in (*MODELS, "persistence"):
        mu, p, score, vs = predictions(data, arm)
        se = (mu - y) ** 2
        brier = (p - (y <= 1)) ** 2
        joint = ((vs - observed) ** 2).mean(1)
        metrics[arm] = dict(mse=se, crps=score, brier=brier, variogram=joint)
        for h in range(4):
            q = p[:, h]
            category = np.minimum((q * 10).astype(int), 9)
            ece = 0
            for b in np.unique(category):
                group = category == b
                rate = (y[group, h] <= 1).mean()
                expected = q[group].mean()
                ece += group.mean() * abs(rate - expected)
                tables["calibration"].append(
                    dict(arm=arm, h=h + 1, bin=b, n=group.sum(), predicted=expected, observed=rate)
                )
            tables["forecast"].append(
                dict(
                    arm=arm,
                    h=h + 1,
                    n=len(y),
                    rmse=np.sqrt(se[:, h].mean()),
                    mse=se[:, h].mean(),
                    bias=(mu[:, h] - y[:, h]).mean(),
                    crps=score[:, h].mean(),
                    brier=brier[:, h].mean(),
                    ece=ece,
                    probability=q.mean(),
                    frequency=(y[:, h] <= 1).mean(),
                )
            )
        tables["joint"].append(
            dict(
                arm=arm,
                n=len(y),
                mse=se.mean(),
                crps=score.mean(),
                variogram=joint.mean(),
                brier=brier.mean(),
            )
        )
    for arm, ref in (*PAIRS, ("base", "persistence")):
        for metric, values in metrics[arm].items():
            delta = values - metrics[ref][metric]
            by_h = [delta] if delta.ndim == 1 else [delta.mean(1), *delta.T]
            for h, per_origin in enumerate(by_h):
                mean, lo, hi = days.interval(per_origin)
                tables["paired_forecast"].append(
                    dict(arm=arm, ref=ref, metric=metric, h=h, delta=mean, lo=lo, hi=hi, n=len(y))
                )
    return metrics


def noise(data, days, tables, moments):
    variances = {}
    for method, (mu, second) in moments.items():
        var = second - mu**2
        variances[method] = var
        error = (data["y"] - mu) ** 2
        for h in range(4):
            value, lo, hi = days.interval(var[:, h])
            diff, left, right = days.interval(error[:, h] - var[:, h])
            tables["noise"].append(
                dict(
                    method=method,
                    h=h + 1,
                    n=len(mu),
                    plugin=value,
                    lo=lo,
                    hi=hi,
                    invalid=((var[:, h] < 0) | (second[:, h] > 2 * mu[:, h])).mean(),
                    residual_mse=error[:, h].mean(),
                    residual_minus_plugin=diff,
                    gap_lo=left,
                    gap_hi=right,
                )
            )
    for h, v in enumerate((variances["ridge"] - variances["mlp"]).T, 1):
        mean, lo, hi = days.interval(v)
        tables["noise_gap"].append(dict(h=h, ridge_minus_mlp=mean, lo=lo, hi=hi))


def economics(data, days, tables):
    fees = data["fees"]
    n = len(fees)
    truth = fees.argmin(1) + 1
    best = fees.min(1)
    offsets = {k[:-7]: v for k, v in data.items() if k.endswith("_offset")}
    offsets.update(oracle=truth, now=np.ones_like(truth))
    cost = {}
    for arm, off in offsets.items():
        assert np.all((off >= 1) & (off <= 5))
        c = fees[np.arange(n), off - 1]
        cost[arm] = c
        tables["cost"].append(
            dict(
                arm=arm,
                n=n,
                cost=c.mean(),
                regret=(c - best).mean(),
                accuracy=(off == truth).mean(),
                **{f"n{i}": (off == i).sum() for i in range(1, 6)},
            )
        )
    pairs = list(PAIRS)
    if "kairos" in cost:
        pairs.extend((m, "kairos") for m in MODELS)
    for arm, ref in pairs:
        delta = cost[arm] - cost[ref]
        changed = offsets[arm] != offsets[ref]
        assert not delta[~changed].any()
        root = (offsets[arm] == 1) != (offsets[ref] == 1)
        for span in (1, 3):
            avg, lo, hi = days.interval(delta, span=span)
            tables["paired_cost"].append(
                dict(
                    arm=arm,
                    ref=ref,
                    span=span,
                    n=n,
                    delta=avg,
                    lo=lo,
                    hi=hi,
                    changed=changed.sum(),
                    share=changed.mean(),
                    root_changed=root.mean(),
                    cheaper=(delta < 0).sum(),
                    dearer=(delta > 0).sum(),
                )
            )
        if arm == "activity":
            for day in np.unique(days.ids):
                use = days.ids == day
                tables["daily"].append(
                    dict(
                        arm=arm,
                        ref=ref,
                        utc=str(pd.Timestamp(days.days[day], unit="D").date()),
                        n=use.sum(),
                        sum_wei=delta[use].sum(),
                        mean_wei=delta[use].mean(),
                        changed=changed[use].sum(),
                    )
                )
        if ref not in ("base", "tcn"):
            continue
        # First different action on a shared history. No episode counted twice.
        step = np.minimum(offsets[arm], offsets[ref]) - 1
        visited = np.arange(4)[None, :] <= step[:, None]
        near = np.abs(data[ref + "_margin"]) < 0.002
        flip_total = 0
        for j in range(4):
            for flag in (True, False):
                use = visited[:, j] & (near[:, j] == flag)
                flips = use & (step == j) & changed
                flip_total += flips.sum()
                diff, lo, hi = days.interval(delta, flips)
                tables["margins"].append(
                    dict(
                        arm=arm,
                        ref=ref,
                        step=j + 1,
                        near=flag,
                        visited=use.sum(),
                        flips=flips.sum(),
                        changed_fraction=flips.sum() / max(use.sum(), 1),
                        delta_if_changed=diff,
                        lo=lo,
                        hi=hi,
                        contribution=delta[flips].sum() / n,
                    )
                )
        assert flip_total == changed.sum()
        close_at_flip = near[np.arange(n), np.minimum(step, 3)]
        for flag in (True, False):
            flips = changed & (close_at_flip == flag)
            diff, lo, hi = days.interval(delta, flips)
            contribution, left, right = days.interval(delta * flips)
            tables["first_change"].append(
                dict(
                    arm=arm,
                    ref=ref,
                    near=flag,
                    flips=flips.sum(),
                    visits=(visited & (near == flag)).sum(),
                    delta_if_changed=diff,
                    lo=lo,
                    hi=hi,
                    contribution=contribution,
                    contribution_lo=left,
                    contribution_hi=right,
                )
            )
            use = near[:, 0] == flag
            diff, lo, hi = days.interval(delta, use)
            tables["root"].append(
                dict(
                    arm=arm,
                    ref=ref,
                    near=flag,
                    n=use.sum(),
                    offset_changed=changed[use].mean(),
                    action_changed=root[use].mean(),
                    delta=diff,
                    lo=lo,
                    hi=hi,
                )
            )
    return cost


def compression(data, cost, metrics, tables, days):
    # Compare high/low dispersion inside the very same state, using identical state weights.
    s = data["base_state"]
    high = data["base_high"]
    counts = np.bincount(2 * s + high, minlength=2048).reshape(-1, 2)
    both = counts.min(1) > 0
    values = dict(
        sd=data["base_dispersion"],
        mse=metrics["base"]["mse"].mean(1),
        mse1=metrics["base"]["mse"][:, 0],
        crps=metrics["base"]["crps"].mean(1),
        regret=cost["base"] - cost["oracle"],
        unseen=data["base_counts"] == 0,
    )
    if "kairos" in cost:
        values["vs_kairos"] = cost["base"] - cost["kairos"]
    weight = np.zeros(len(s))
    for flag in (False, True):
        chosen = (high == flag) & both[s]
        w = counts[s[chosen]].sum(1) / counts[s[chosen], int(flag)]
        weight[chosen] = w if flag else -w
        tables["compression"].append(
            dict(
                high=flag,
                n=chosen.sum(),
                states=both.sum(),
                n_excluded=(~both[s]).sum(),
                **{k: np.average(v[chosen], weights=w) for k, v in values.items()},
            )
        )

    # Hold the common state weights fixed and resample UTC days jointly.
    draws = days.draws[3]
    for key, v in values.items():
        sampled = []
        for flag in (False, True):
            w = np.abs(weight) * (high == flag)
            denominator = draws @ np.bincount(days.ids, weights=w)
            sampled.append((draws @ np.bincount(days.ids, weights=w * v)) / denominator)
        lo, hi = np.quantile(sampled[1] - sampled[0], [0.025, 0.975])
        groups = tables["compression"]
        tables["compression_gap"].append(
            dict(metric=key, delta=groups[1][key] - groups[0][key], lo=lo, hi=hi)
        )


def audit_forecast(name, data, tables):
    # Reconstruct the original 40-point quadrature solely to reconcile published numbers.
    files = {"first": OUTPUT / f"forecast_{name}.csv"}
    if name == "validation":
        files["base"] = RESULTS / "kernel_forecast_validation.csv"
    for arm, file in files.items():
        tab = pd.read_csv(file)
        law, marks, state = [data[f"{arm}_{key}"] for key in ("law", "marks", "state")]
        hit = marks[:, :, None] <= GRID
        for h in range(4):
            cdf = np.einsum("im,imt->it", law[:, h], hit)
            y = data["y"][:, h]
            idx = np.searchsorted(GRID, y)
            tail = np.column_stack((np.cumsum(cdf[:, ::-1], axis=1)[:, ::-1], np.zeros(len(cdf))))
            approx = (
                2
                / len(GRID)
                * ((cdf**2).sum(1)[state] + len(GRID) - idx - 2 * tail[state, idx]).mean()
            )
            published = tab[tab.horizon == h + 1]
            old = np.average(published.crps, weights=published.n)
            old_mse = np.average(published.rmse**2, weights=published.n)
            now = next(r for r in tables["forecast"] if r["arm"] == arm and r["h"] == h + 1)
            np.testing.assert_allclose([approx, now["mse"]], [old, old_mse], atol=1e-12, rtol=0)
            tables["audit_forecast"].append(
                dict(
                    arm=arm,
                    h=h + 1,
                    mse_difference=now["mse"] - old_mse,
                    archived_grid=old,
                    replay_grid=approx,
                    exact=now["crps"],
                )
            )


def reduce_one(name):
    d = DEST / name
    manifest = json.loads((d / "check.json").read_text())
    for file in ("moments.npz", "evidence.npz", "support.csv"):
        assert digest(d / file) == manifest[file.split(".")[0]]
    with np.load(d / "evidence.npz") as file:
        data = dict(file)
    meta = json.loads((d / "inputs.json").read_text())
    assert len(data["parent"]) == meta["n_eval"] and np.all(np.diff(data["parent"]) == 1)
    days = Days(data["ts"])
    tables = defaultdict(list)
    tables["splits"].append({k: v for k, v in meta.items() if k not in ("sha256", "fold")})
    tables["support"] = pd.read_csv(d / "support.csv").to_dict("records")
    with np.load(d / "moments.npz") as m:
        noise(data, days, tables, m)
    metrics = forecasts(data, days, tables)
    cost = economics(data, days, tables)
    compression(data, cost, metrics, tables, days)
    if name in ("validation", "testing"):
        audit_forecast(name, data, tables)
        scores = pd.read_csv(RESULTS / f"scores_{name}.csv").set_index("law")
        for arm, key in (("base", "winner"), ("first", "previous"), ("kairos", "kairos")):
            np.testing.assert_allclose(
                cost[arm].mean(), scores.loc[key, "selected_wei"], rtol=0, atol=1e-6
            )
        if name == "validation":
            lock = json.loads((DEST / "selection.json").read_text())
            assert {a: int(cost[a].sum()) for a in ("base", *ARMS)} == lock["total_wei"]
    print(name, len(days.days), "days verified", flush=True)
    return {k: pd.DataFrame(v).assign(fold=name) for k, v in tables.items()}


def main():
    all_folds = [reduce_one(name) for name in SPLITS]
    for key in all_folds[-1]:
        table = pd.concat([fold[key] for fold in all_folds if key in fold], ignore_index=True)
        table.to_csv(DEST / f"{key}.csv", index=False)


if __name__ == "__main__":
    main()
