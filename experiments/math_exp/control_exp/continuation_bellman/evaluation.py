"""Score matched actions after replay. Horizon fees enter here only as outcomes."""

from itertools import combinations

import numpy as np
import pandas as pd

from ..stopping_metrics import _draw_counts, _levels


def _price_bands(price, cuts):
    cuts = np.asarray(cuts, dtype=np.float64)
    if cuts.shape != (3,) or not np.isfinite(cuts).all() or np.any(np.diff(cuts) < 0):
        raise ValueError("Supply the three ordered training quartiles of the known price")
    return 1 + np.searchsorted(cuts, price, side="left")


def _paired(daily, pairs, resamples, seed):
    metrics = ["selected_wei", "regret_wei", "savings_pct", "accuracy_pct"]
    metrics += [f"offset_{i}_pct" for i in range(1, 6)]
    per_rule = {name: part.set_index("date").sort_index() for name, part in daily.groupby("law")}
    sample = next(iter(per_rule.values()))
    days = pd.to_datetime(sample.index)
    if (
        len(days) < 3
        or not (np.diff(days.to_numpy("datetime64[D]")) == np.timedelta64(1, "D")).all()
    ):
        raise ValueError("Bootstrap requires at least three consecutive UTC days")
    n = sample.n.to_numpy()
    records = []
    for span in (1, 3):
        draws = _draw_counts(len(n), span, resamples, seed) * n
        for model, reference in pairs:
            left, right = per_rule[model], per_rule[reference]
            pd.testing.assert_series_equal(left.n, right.n)
            values = (left[metrics] - right[metrics]).to_numpy()
            point = np.average(values, axis=0, weights=n)
            intervals = np.quantile(
                (draws @ values) / draws.sum(axis=1)[:, None], [0.025, 0.975], axis=0
            )
            for i, metric in enumerate(metrics):
                records.append(
                    dict(
                        candidate=model,
                        reference=reference,
                        metric=metric,
                        span_days=span,
                        delta=point[i],
                        lower=intervals[0, i],
                        upper=intervals[1, i],
                        n=n.sum(),
                        days=len(n),
                        resamples=resamples,
                        seed=seed,
                    )
                )
    return pd.DataFrame(records)


def evaluate(
    fees,
    timestamps,
    offsets,
    price_cuts,
    *,
    candidate,
    expected=None,
    tail_cuts=None,
    resamples=5000,
    seed=2026,
):
    """Integer wei, UTC seconds, one-based offsets; cuts fixed on development training.

    Report per-origin savings (%) versus immediate and reduction in aggregate mean
    cost (%) versus KAIROS. CIs pair origins and weight sampled days by their sizes.
    """
    fees = np.asarray(fees)
    timestamps = np.asarray(timestamps)
    if (
        timestamps.shape != (len(fees),)
        or timestamps.dtype.kind not in "iu"
        or np.any(np.diff(timestamps.astype("int64")) <= 0)
    ):
        raise ValueError("Expected one increasing UTC second timestamp per matched origin")
    if (
        fees.ndim != 2
        or fees.shape[1] != 5
        or fees.dtype.kind not in "iu"
        or not len(fees)
        or fees.min() < 1
    ):
        raise ValueError("Expected positive integer wei outcomes of shape (n, 5)")
    if fees.max() > np.iinfo(np.int64).max:
        raise ValueError("Cannot represent a fee in signed wei")
    fees = fees.astype(np.int64, copy=False)
    if "kairos" not in offsets or candidate == "kairos" or candidate not in offsets:
        raise ValueError("Specify the candidate and the matched KAIROS rolling baseline")
    names = [candidate, *(key for key in offsets if key not in (candidate, "kairos")), "kairos"]
    choices = {
        (name, "rolling" if name == "kairos" else "bellman"): offsets[name] for name in names
    }
    # A finite, unconstrained regression may produce a negative estimate. Keep this
    # diagnostic observable rather than clipping the fitted decision threshold.
    band = _price_bands(fees[:, 0], price_cuts)
    scores, daily, prices = _levels(fees, timestamps, band, choices, {})
    if expected:
        for name, values in expected.items():
            values = np.asarray(values, dtype=float)
            if name not in offsets or values.shape != (len(fees),) or not np.isfinite(values).all():
                raise ValueError("Expected one finite origin-time value estimate per origin")
            for table, keys, ids in (
                (scores, None, None),
                (
                    daily,
                    pd.to_datetime(timestamps, unit="s", utc=True).strftime("%Y-%m-%d"),
                    "date",
                ),
                (prices, band, "band"),
            ):
                rows = table.law == name
                if ids is None:
                    table.loc[rows, "expected_wei"] = values.mean()
                else:
                    means = pd.Series(values).groupby(keys).mean()
                    table.loc[rows, "expected_wei"] = table.loc[rows, ids].map(means)
                table.loc[rows, "expected_n"] = table.loc[rows, "n"]
                table.loc[rows, "expected_gwei"] = table.loc[rows, "expected_wei"] / 1e9
    scores["mean_cost_reduction_vs_kairos_pct"] = (
        100
        * (scores.loc[scores.law == "kairos", "selected_wei"].item() - scores.selected_wei)
        / scores.loc[scores.law == "kairos", "selected_wei"].item()
    )
    prices[["cut25_train_wei", "cut50_train_wei", "cut75_train_wei"]] = np.asarray(price_cuts)
    pairs = list(combinations(names, 2))
    paired = _paired(daily, pairs, resamples, seed)
    idx = np.arange(len(fees))
    cost = {name: fees[idx, np.asarray(offsets[name], dtype=np.int64) - 1] for name in names}
    records = []
    for model, reference in pairs:
        delta = cost[model] - cost[reference]
        changed = np.asarray(offsets[model]) != np.asarray(offsets[reference])
        for quartile in range(5):  # zero denotes all prices
            mask = np.ones(len(fees), dtype=bool) if quartile == 0 else band == quartile
            for sign, condition in (
                ("all", mask),
                ("favorable", mask & (delta < 0)),
                ("equal", mask & (delta == 0)),
                ("unfavorable", mask & (delta > 0)),
            ):
                n = int(condition.sum())
                total = delta[condition].sum(dtype=np.float64)
                records.append(
                    dict(
                        candidate=model,
                        reference=reference,
                        price_quartile=quartile,
                        sign=sign,
                        n=n,
                        share_of_cohort=n / len(fees),
                        different_offset_n=changed[condition].sum(),
                        mean_delta_wei=total / n if n else np.nan,
                        contribution_wei=total / len(fees),
                    )
                )
    tables = dict(
        scores=scores, daily=daily, price=prices, paired=paired, decomposition=pd.DataFrame(records)
    )
    delta = cost[candidate] - cost["kairos"]
    days, day_idx, day_counts = np.unique(
        timestamps // 86400, return_inverse=True, return_counts=True
    )
    daily_sums = np.bincount(day_idx, weights=delta)
    tables["daily_influence"] = pd.DataFrame(
        dict(
            date=pd.to_datetime(days, unit="D", utc=True).strftime("%Y-%m-%d"),
            n=day_counts,
            delta_wei=daily_sums / day_counts,
            contribution_wei=daily_sums / len(fees),
            delta_excluding_day_wei=(daily_sums.sum() - daily_sums) / (len(fees) - day_counts),
        )
    )
    if tail_cuts is not None:
        cut95, cut99 = map(float, tail_cuts)
        if not (np.isfinite(cut99) and 0 < cut95 <= cut99):
            raise ValueError("Supply finite ordered training price p95 and p99")
        groups = [
            ("at_most_p95", fees[:, 0] <= cut95),
            ("above_p95_to_p99", (fees[:, 0] > cut95) & (fees[:, 0] <= cut99)),
            ("above_p99", fees[:, 0] > cut99),
        ]
        tail = []
        for label, ix in groups:
            n = int(ix.sum())
            sums = np.bincount(day_idx[ix], weights=delta[ix], minlength=len(days))
            counts = np.bincount(day_idx[ix], minlength=len(days))
            tail.append(
                dict(
                    group=label,
                    p95_train_wei=cut95,
                    p99_train_wei=cut99,
                    n=n,
                    days=np.count_nonzero(counts),
                    largest_day_n=counts.max(),
                    delta_wei=sums.sum() / n if n else np.nan,
                    contribution_wei=sums.sum() / len(fees),
                )
            )
        tables["price_tail"] = pd.DataFrame(tail)
    return tables


def continuation_diagnostics(fees, q, price_cuts, *, offsets=None):
    """Evaluate every frozen continuation against two observable out-of-sample targets.

    q[:, j] is Q_(5-j) at the j-th visited parent, evaluated even for stopped
    episodes. 'all' represents forced arrival; 'reached' is the policy's own
    population. Loss to the retrospectively better of two actions is descriptive.
    """
    from .backward import stop_now

    fees, q = np.asarray(fees, dtype=float), np.asarray(q, dtype=float)
    if fees.ndim != 2 or not len(fees) or fees.shape[1] != 5 or q.shape != (len(fees), 4):
        raise ValueError("Expected five outcome prices and four Q estimates per origin")
    if not np.isfinite(fees).all() or not np.isfinite(q).all() or (fees <= 0).any():
        raise ValueError("Expected finite Q and strictly positive prices")
    send = stop_now(fees[:, :-1], q)
    selected = np.where(send.any(axis=1), send.argmax(axis=1) + 1, 5)
    if offsets is not None:
        np.testing.assert_array_equal(selected, offsets)
    suffix_cost = fees[:, -1]
    records = []
    for j in reversed(range(4)):
        price, continuation = fees[:, j], q[:, j]
        learned_child = fees[:, -1] if j == 3 else np.minimum(fees[:, j + 1], q[:, j + 1])
        fitted_residual = continuation - learned_child
        realized_residual = continuation - suffix_cost
        predicted_margin = continuation - price
        realized_margin = suffix_cost - price
        gap_bps = 1e4 * predicted_margin / price
        band = _price_bands(price, price_cuts)
        stop_loss = np.where(send[:, j], np.maximum(-realized_margin, 0), 0)
        wait_loss = np.where(~send[:, j], np.maximum(realized_margin, 0), 0)
        applied_cost = np.where(send[:, j], price, suffix_cost)
        estimated_cost = np.minimum(price, continuation)
        groups = [("overall", "all", np.ones(len(q), dtype=bool))]
        groups.extend(("price_quartile", str(i), band == i) for i in range(1, 5))
        edges = [0, 5, 20, 100, np.inf]
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            groups.append(
                ("abs_margin_bp", f"[{lo},{hi})", (np.abs(gap_bps) >= lo) & (np.abs(gap_bps) < hi))
            )
        signed_edges = [-np.inf, -100, -20, 0, 20, 100, np.inf]
        for lo, hi in zip(signed_edges[:-1], signed_edges[1:], strict=True):
            groups.append(("predicted_margin_bp", f"[{lo},{hi})", (gap_bps >= lo) & (gap_bps < hi)))
        for population, alive in (
            ("all", np.ones(len(q), dtype=bool)),
            ("reached", selected >= j + 1),
        ):
            for grouping, label, mask in groups:
                ix = alive & mask
                n = int(ix.sum())
                if n == 0:
                    continue
                records.append(
                    dict(
                        k=5 - j,
                        opportunity=j + 1,
                        population=population,
                        grouping=grouping,
                        group=label,
                        n=n,
                        q_wei=continuation[ix].mean(),
                        fitted_target_wei=learned_child[ix].mean(),
                        realized_continuation_wei=suffix_cost[ix].mean(),
                        bias_fitted_wei=fitted_residual[ix].mean(),
                        rmse_fitted_wei=np.sqrt(np.mean(fitted_residual[ix] ** 2)),
                        bias_realized_wei=realized_residual[ix].mean(),
                        rmse_realized_wei=np.sqrt(np.mean(realized_residual[ix] ** 2)),
                        predicted_margin_wei=predicted_margin[ix].mean(),
                        realized_margin_wei=realized_margin[ix].mean(),
                        predicted_margin_bp=gap_bps[ix].mean(),
                        realized_margin_bp=np.mean(1e4 * realized_margin[ix] / price[ix]),
                        predicted_policy_cost_wei=estimated_cost[ix].mean(),
                        realized_policy_cost_wei=applied_cost[ix].mean(),
                        stop_n=send[ix, j].sum(),
                        costly_stop_n=(stop_loss[ix] > 0).sum(),
                        costly_wait_n=(wait_loss[ix] > 0).sum(),
                        stop_loss_per_visit_wei=stop_loss[ix].mean(),
                        wait_loss_per_visit_wei=wait_loss[ix].mean(),
                    )
                )
        suffix_cost = applied_cost
    np.testing.assert_array_equal(suffix_cost, fees[np.arange(len(fees)), selected - 1])
    return pd.DataFrame(records).sort_values(
        ["opportunity", "population", "grouping", "group"], ignore_index=True
    )
