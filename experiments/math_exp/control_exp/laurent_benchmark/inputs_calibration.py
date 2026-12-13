"""Validate LBF against signed public fresh transactions at their actual offers."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.end_to_end.laurent import ALPHAS, SEED


def score(rows, hours):
    p = rows.p_pred.to_numpy()
    y = rows.y5.to_numpy("float64")
    n = len(y)
    if n == 0 or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Missing sample or invalid probability")
    known = ~np.isnan(y)
    lower, upper = np.where(known, y, 0), np.where(known, y, 1)
    squared_error = (y - p) ** 2
    score0, score1 = p**2, (1 - p) ** 2
    # One row per UTC hour, including hours with no matches; sample within each day.
    grouped = (
        pd.DataFrame(dict(hour=rows.hour.to_numpy(), n=1, lower=lower, upper=upper, p=p))
        .groupby("hour")
        .sum()
        .reindex(hours, fill_value=0)
    )
    rng = np.random.default_rng(SEED)
    rep = np.zeros((5000, 4))
    for _, piece in grouped.groupby(grouped.index // 24):
        indices = rng.integers(len(piece), size=(len(rep), len(piece)))
        rep += piece.to_numpy()[indices].sum(axis=1)
    rep = rep[rep[:, 0] > 0]
    success = rep[:, 1:3] / rep[:, [0]]
    error = success - rep[:, [3]] / rep[:, [0]]

    def ci(arr):
        return np.quantile(arr[:, 0], 0.025), np.quantile(arr[:, 1], 0.975)

    lb, ub = ci(success)
    elb, eub = ci(error)
    return dict(
        n_hashes=n,
        n_parents=rows.parent_height.nunique(),
        included=int(np.sum(y == 1)),
        failed=int(np.sum(y == 0)),
        unknown=int(np.sum(~known)),
        mean_p=p.mean(),
        lower=lower.mean(),
        upper=upper.mean(),
        lower95=lb,
        upper95=ub,
        residual_lower95=elb,
        residual_upper95=eub,
        brier_lower=np.where(known, squared_error, np.minimum(score0, score1)).mean(),
        brier_upper=np.where(known, squared_error, np.maximum(score0, score1)).mean(),
        bootstrap_draws_nonempty=len(rep),
        hours=len(grouped),
    )


def main(root, forecasts=None):
    data = root / "outputs/control_exp"
    dest = data / "laurent_benchmark/inputs"
    dest.mkdir(parents=True, exist_ok=True)
    forecasts = forecasts or data / "laurent_benchmark/forecast"
    marks = pd.read_parquet(
        data / "e2e_validation/histories/landmarks.parquet",
        filters=[
            ("population", "==", "fresh"),
            ("common_economic_origin", "==", True),
            ("wide_cap", "==", True),
            ("split", "in", ["validation", "test"]),
        ],
    )
    if (
        marks.tx_hash.duplicated().any()
        or marks.basis.eq("spent_before_origin").any()
        or not marks.lag_ms.between(1, 1000).all()
    ):
        raise ValueError("Invalid incident factual cohort")
    blocks = pd.read_parquet(
        data / "end_to_end/cohort/blocks.parquet",
        columns=["parent_height", "cutoff_ms", "base_wei"],
    ).set_index("parent_height")
    starts = pd.read_parquet(
        data / "end_to_end/cohort/episodes.parquet", columns=["parent_height", "split"]
    )
    starts["hour"] = starts.parent_height.map(blocks.cutoff_ms) // 3_600_000
    frames = []
    for day, part in marks.groupby("day", sort=True):
        probabilities = pd.read_parquet(forecasts / f"calibration_{day}.parquet").rename(
            columns={"tip_wei": "q_wei"}
        )
        keys = ["parent_height", "q_wei"]
        if probabilities.groupby(keys).p_pred.nunique().max() != 1:
            raise ValueError("One parent and quote has different LBF probabilities")
        part = part.merge(
            probabilities[keys + ["p_pred"]].drop_duplicates(),
            on=keys,
            how="left",
            validate="many_to_one",
        )
        actions = pd.read_parquet(forecasts / f"actions_{day}.parquet")
        for alpha in ALPHAS:
            q = actions.loc[actions.alpha.eq(alpha)].set_index("parent_height")
            at_quote = part.q_wei == part.parent_height.map(q.q_wei)
            if not np.array_equal(
                part.p_pred[at_quote], part.parent_height[at_quote].map(q.p_pred)
            ):
                raise ValueError("Forecast disagrees between factual bid and suggested quote")
            part[f"exact_{int(alpha * 100)}"] = at_quote
        frames.append(part)
    frame = pd.concat(frames, ignore_index=True)
    frame["hour"] = frame.parent_height.map(blocks.cutoff_ms) // 3_600_000
    frame["paid_wei_per_gas"] = np.where(
        frame.y5.eq(1),
        frame.confirmed_height.map(blocks.base_wei) + frame.q_wei,
        np.where(frame.y5.eq(0), 0, np.nan),
    )
    frame["probability_bin"] = pd.cut(
        frame.p_pred,
        [0, 0.5, 0.8, 0.9, 0.95, 0.99, 1],
        right=True,
        include_lowest=True,
        precision=2,
    ).astype(str)
    frame.to_parquet(dest / "factual_predictions.parquet", index=False)
    results = []
    for split, period in frame.groupby("split"):
        hours = np.sort(starts.loc[starts.split.eq(split), "hour"].unique())
        samples = [("all", "all", period)]
        samples += [("prediction_bin", str(b), v) for b, v in period.groupby("probability_bin")]
        samples += [
            ("exact_alpha", f"{a:.2f}", period[period[f"exact_{int(a * 100)}"]]) for a in ALPHAS
        ]
        for kind, value, sample in samples:
            if len(sample):
                results.append(
                    dict(
                        split=split,
                        kind=kind,
                        value=value,
                        denominator_hashes=len(period),
                        **score(sample, hours),
                    )
                )
    result = pd.DataFrame(results)
    result.to_csv(dest / "factual_calibration.csv", index=False)
    print(
        result.loc[
            result.kind.ne("prediction_bin"),
            [
                "split",
                "kind",
                "value",
                "n_hashes",
                "unknown",
                "mean_p",
                "lower",
                "upper",
                "residual_lower95",
                "residual_upper95",
            ],
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd())
    cli.add_argument("--forecasts", type=Path)
    arg = cli.parse_args()
    main(arg.root, arg.forecasts)
