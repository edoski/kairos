"""Five-block factual bounds for newly observed transfers at their own observed priority."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv

from experiments.math_exp.control_exp.mempool_audit import sha256

from .cohort import DAYS
from .rolling import _rosters

GAS = 21000
EDGES = [-1, 0, 1000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000, np.inf]


def bound_summary(rows):
    n = len(rows)
    observed = rows.included
    unknown = observed.isna()
    known_cost = rows.paid_wei_per_gas.sum()
    return dict(
        n=n,
        parents=rows.parent_height.nunique(),
        included=int(observed.sum()),
        missed=int(observed.eq(0).sum()),
        unresolved=int(unknown.sum()),
        inclusion_lower=observed.fillna(0).mean(),
        inclusion_upper=observed.fillna(1).mean(),
        mean_paid_lower=known_cost / n,
        mean_paid_upper=(known_cost + rows.max_pay_wei_per_gas[unknown].sum()) / n,
        included_mean_wei_per_gas=rows.paid_wei_per_gas[observed.eq(1)].mean(),
    )


def fresh_day(day, blocks, episodes, directory):
    cols = [
        "hash",
        "from",
        "nonce",
        "chain_id",
        "timestamp_ms",
        "tx_type",
        "gas",
        "gas_tip_cap",
        "gas_fee_cap",
        "included_at_block_height",
        "included_block_timestamp_ms",
    ]
    types = {k: pa.string() if k in ["hash", "from"] else pa.int64() for k in cols}
    with ZipFile(directory / f"{day}.csv.zip") as archive, archive.open(f"{day}.csv") as stream:
        table = csv.read_csv(
            stream,
            read_options=csv.ReadOptions(use_threads=False),
            convert_options=csv.ConvertOptions(include_columns=cols, column_types=types),
        )
    raw = table.to_pandas(types_mapper=pd.ArrowDtype)
    if not raw.chain_id.eq(1).all() or raw[["timestamp_ms", "from", "nonce"]].isna().any().any():
        raise ValueError(f"Invalid chain or identity {day}")
    # Earliest eligible-gas transaction of any type per sender/nonce/day.
    available = raw.loc[raw.gas.ge(GAS), ["from", "nonce", "timestamp_ms"]].sort_values(
        "timestamp_ms", kind="stable"
    )
    first = available.index[~available.duplicated(["from", "nonce"])]
    subset = raw.loc[first]
    subset = subset.loc[subset.tx_type.eq(2) & subset.gas.eq(GAS)].copy()
    times = blocks.cutoff_ms.to_numpy()
    heights = blocks.parent_height.to_numpy()
    base = blocks.base_wei.to_numpy()
    observed = subset.timestamp_ms.to_numpy("int64")
    q = subset.gas_tip_cap.to_numpy("int64")
    i = np.searchsorted(times, observed, side="left") - 1
    safe = i.clip(0, len(times) - 1)
    h = heights[safe]
    eligible = (
        (i >= 0)
        & (i + 5 < len(times))
        & (observed > times[safe])
        & (observed <= times[safe] + 1000)
    )
    eligible &= np.isin(h, episodes.parent_height)
    eligible &= (
        subset.gas_fee_cap.to_numpy("int64")
        >= np.ceil(blocks.next_base_wei.to_numpy()[safe] * 1.125**4 + 10) + q
    )
    selected = subset.loc[eligible].copy()
    loc = i[eligible]
    h = heights[loc]
    q = q[eligible]
    send_at = selected.timestamp_ms.to_numpy("int64")
    target = selected.included_at_block_height.fillna(0).to_numpy("int64")
    t_inside = (target >= heights[0]) & (target <= heights[-1])
    tidx = (target - heights[0]).clip(0, len(times) - 1)
    confirmed = t_inside & (
        selected.included_block_timestamp_ms.fillna(0).to_numpy("int64")
        == 1000 * blocks.timestamp.to_numpy()[tidx]
    )
    rosters = _rosters(
        directory,
        blocks.rename(columns={"base_wei": "base_fee_per_gas"}).set_index("parent_height"),
    )
    in_roster = np.fromiter((int(t) in rosters for t in target), bool)
    roster_checked = confirmed & in_roster
    if not all(
        tx in rosters[int(t)]
        for tx, t in zip(selected["hash"][roster_checked], target[roster_checked], strict=True)
    ):
        raise ValueError(
            "Historical hash does not appear on the corresponding sampled canonical roster"
        )
    highest_fee = np.max(base[loc[:, None] + np.arange(1, 6)], axis=1) + q
    if np.any(selected.gas_fee_cap.to_numpy("int64") < highest_fee):
        raise ValueError("An ex ante nonbinding cap binds in the observed five-block path")
    late = confirmed & (target <= h)
    included = confirmed & (target > h) & (target <= h + 5)
    missed = confirmed & (target > h + 5)
    # Unaligned hashes remain unresolved. Late observations refer to an already mined transfer.
    result = pd.DataFrame(
        dict(
            day=day,
            split=episodes.split.iloc[0],
            parent_height=h,
            tx_hash=selected["hash"].to_numpy(),
            q_wei=q,
            lag_ms=send_at - times[loc],
            reported_height=target,
            aligned_same_day=confirmed,
            rpc_hash_checked=roster_checked,
            already_mined=late,
            included=np.where(included, 1.0, np.where(missed, 0.0, np.nan)),
            paid_wei_per_gas=np.where(included, base[tidx] + q, np.where(missed, 0.0, np.nan)),
            max_pay_wei_per_gas=highest_fee,
        )
    )
    if not result.lag_ms.between(1, 1000).all() or result.tx_hash.duplicated().any():
        raise ValueError("Factual arrival timing or duplicate")
    return result


def main(root):
    parent = root / "outputs/control_exp"
    out = parent / "end_to_end"
    dest = out / "fresh_identity"
    dest.mkdir(parents=True, exist_ok=True)
    blocks = pd.read_parquet(out / "cohort/blocks.parquet")
    ep = pd.read_parquet(out / "cohort/episodes.parquet")
    manifest = json.loads((out / "cohort/manifest.json").read_text())
    files = {}
    details = []
    for day in DAYS:
        path = dest / f"{day}.parquet"
        directory = parent / ("mempool_pilot" if day == "2026-07-19" else "phase7_6/days") / day
        data = fresh_day(day, blocks[blocks.day.eq(day)], ep[ep.day.eq(day)], directory)
        tmp = path.with_suffix(".tmp")
        data.to_parquet(tmp, index=False)
        tmp.replace(path)
        files[day] = sha256(path)
        details.append(data)
        print(day, len(data), flush=True)
    all_rows = pd.concat(details, ignore_index=True)
    rows = all_rows[~all_rows.already_mined].copy()
    bands = pd.cut(rows.q_wei, EDGES)
    records = []
    for split, data in rows.groupby("split"):

        def add(kind, label, part, split=split):
            if len(part):
                records.append(
                    dict(split=split, kind=kind, label=str(label), **bound_summary(part))
                )

        add("all", "all", data)
        for band, part in data.groupby(bands, observed=True):
            add("tip_band", band, part)
        for q, part in data.groupby("q_wei"):
            if q in [0, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000]:
                add("exact_wei", q, part)
    summary = pd.DataFrame(records)
    summary.to_csv(dest / "bounds.csv", index=False)
    (dest / "manifest.json").write_text(
        json.dumps(
            dict(
                episodes_sha256=manifest["episodes_sha256"],
                day_sha256=files,
                rows_before_late_exclusion=len(all_rows),
                already_mined=int(all_rows.already_mined.sum()),
                cross_day_duplicate_hashes=int(rows.tx_hash.duplicated().sum()),
                gas=GAS,
                selection=(
                    "Strict first observation in (cutoff,cutoff+1s], type 2, gas 21000, "
                    "nonbinding ex ante cap, not already mined"
                ),
                unit="wei/gas",
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        summary.query("kind=='all' or kind=='exact_wei' and label=='10000000'").to_string(
            index=False
        ),
        flush=True,
    )


def score(root):
    from .execution import load_environment

    out = root / "outputs/control_exp/end_to_end"
    dest = out / "fresh_identity"
    env = load_environment(root)
    frames = []
    for day in DAYS[-3:]:
        data = pd.read_parquet(dest / f"{day}.parquet").query("not already_mined").copy()
        keys = ["parent_height", "q_wei", "resolved", "included_within_5"]
        observed = data.assign(
            resolved=data.aligned_same_day, included_within_5=data.included.eq(1)
        )
        lbf = pd.read_parquet(out / f"laurent/calibration_{day}.parquet").rename(
            columns={"tip_wei": "q_wei"}
        )
        pd.testing.assert_series_equal(
            observed.value_counts(keys, sort=False).sort_index(),
            lbf.value_counts(keys, sort=False).sort_index(),
            check_dtype=False,
        )
        fitted = lbf.groupby(["parent_height", "q_wei"]).p_pred.agg(["min", "max"])
        if not fitted["min"].eq(fitted["max"]).all():
            raise ValueError("Different Laurent probability for same origin and fixed bid")
        data = data.join(
            fitted["min"].rename("laurent"), on=["parent_height", "q_wei"], validate="many_to_one"
        )
        p, support = env.hazards(
            data.parent_height, np.repeat(data.q_wei.to_numpy()[:, None], 5, axis=1)
        )
        data["environment"] = 1 - np.prod(1 - p, axis=1)
        data["environment_shared_rank"] = p.max(axis=1)
        data["supported_all"] = support.all(axis=1)
        if data.laurent.isna().any():
            raise ValueError("Missing Laurent prediction for verified original hash")
        frames.append(data)
    frame = pd.concat(frames, ignore_index=True)
    frame.to_parquet(dest / "verified_predictions.parquet", index=False)
    blocks = pd.read_parquet(
        out / "cohort/blocks.parquet", columns=["parent_height", "cutoff_ms"]
    ).set_index("parent_height")
    frame["hour"] = blocks.loc[frame.parent_height, "cutoff_ms"].to_numpy() // 3_600_000
    rows = []
    for split, data in frame.groupby("split"):
        bins = [("all", data)] + [
            (str(q), data[data.q_wei.eq(q)])
            for q in (0, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000)
        ]
        for name, part in bins:
            if not len(part):
                continue
            probs = (
                part[["environment", "environment_shared_rank", "laurent", "supported_all"]]
                .mean()
                .to_dict()
            )
            # Resample chronological clusters jointly for factual bounds and five-block prediction.
            for model in ["environment", "laurent"]:
                group = (
                    part.assign(
                        low=part.included.fillna(0) - part[model],
                        high=part.included.fillna(1) - part[model],
                        n=1,
                    )
                    .groupby("hour")[["n", "low", "high"]]
                    .sum()
                )
                group = group.reindex(sorted(data.hour.unique()), fill_value=0)
                idx = np.random.default_rng(20261211).integers(len(group), size=(5000, len(group)))
                totals = group.to_numpy()[idx].sum(axis=1)
                totals = totals[totals[:, 0] > 0]
                probs[model + "_factual_minus_prediction_low95"] = np.quantile(
                    totals[:, 1] / totals[:, 0], 0.025
                )
                probs[model + "_factual_minus_prediction_high95"] = np.quantile(
                    totals[:, 2] / totals[:, 0], 0.975
                )
            rows.append(dict(split=split, tip=name, **bound_summary(part), **probs))
    pd.DataFrame(rows).to_csv(dest / "calibration.csv", index=False)
    test = frame[frame.split.eq("test")]
    keys = ["parent_height", "q_wei"]
    lbf = pd.read_parquet(out / "laurent_actions.parquet")
    lbf = lbf[lbf.day.ge("2026-07-20")]
    ref = pd.read_parquet(out / "rolling_actions.parquet")
    starts = pd.Index(
        pd.read_parquet(out / "cohort/episodes.parquet").query("split=='test'").parent_height
    )
    ref = ref[ref.origin.isin(starts)]
    m = int(
        json.loads(
            (
                root / "outputs/control_exp/mempool_pilot/2026-07-19/phase7_1/penalty.json"
            ).read_text()
        )["M_wei"]
    )
    plans = {f"laurent_{a}": part[keys] for a, part in lbf.groupby("alpha")}
    plans["rolling_p50_now"] = pd.DataFrame(
        {
            "parent_height": ref.origin[ref.submit_step.eq(1)],
            "q_wei": ref.tip_p50_wei[ref.submit_step.eq(1)].clip(upper=m),
        }
    )
    plans["immediate_p50"] = pd.DataFrame(
        {"parent_height": ref.origin, "q_wei": ref.immediate_p50_wei.clip(upper=m)}
    )
    bellman = pd.read_parquet(out / "bellman_paths.parquet").query(
        "split=='test' and penalty_k==4 and step==1 and q_wei>=0"
    )
    plans.update(
        {
            name: part[keys]
            for name, part in bellman.groupby("policy")
            if name in ["bellman_ar", "bellman_sequential"]
        }
    )
    support = []
    for name, plan in plans.items():
        matches = test.merge(plan, on=keys, validate="many_to_one")
        support.append(
            dict(
                policy=name,
                immediate_offered_origins=len(plan),
                all_test_origins=len(starts),
                factual_same_origin_same_initial_q=len(matches),
                distinct_matching_origins=matches.parent_height.nunique(),
                factual_confirmed=int(matches.included.eq(1).sum()),
                factual_unknown=int(matches.included.isna().sum()),
            )
        )
    pd.DataFrame(support).to_csv(dest / "exact_initial_fee_support.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--score", action="store_true", help="Verify observed outcomes and score existing policies"
    )
    args = parser.parse_args()
    (score if args.score else main)(args.root)
