"""Reconstruct causal comparable tips and replay the four released KAIROS heads."""

import argparse
import json
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv

from experiments.math_exp.control_exp.mempool_audit import sha256
from experiments.math_exp.control_exp.paper_kairos_inference import load_kairos_actions
from experiments.math_exp.control_exp.paper_timing_cohort import load_paper_blocks
from experiments.math_exp.control_exp.paper_timing_metrics import rolling_offsets

DAYS = pd.date_range("2026-07-06", "2026-07-21").date
PERCENTILES = (25, 50, 75)


def _quantile(sorted_tips, percentile, extra_low=0, extra_high=0):
    """Linear sample quantile, rounded up to integer wei; None denotes +infinity."""
    count = len(sorted_tips) + extra_low + extra_high
    if count == 0:
        return None
    index, remainder = divmod((count - 1) * percentile, 100)

    def value(position):
        if position < extra_low:
            return 0
        if position < extra_low + len(sorted_tips):
            return int(sorted_tips[position - extra_low])
        return None

    lower = value(index)
    if lower is None or remainder == 0:
        return lower
    upper = value(index + 1)
    return None if upper is None else lower + ((upper - lower) * remainder + 99) // 100


def _rosters(directory, blocks):
    rosters = {}
    for path in directory.glob("phase3_rpc_*.json"):
        result = json.loads(path.read_bytes()).get("result")
        if not isinstance(result, dict) or "transactions" not in result:
            continue
        h = int(result["number"], 16)
        if h not in blocks.index:
            continue
        row = blocks.loc[h]
        if (
            int(result["timestamp"], 16) != row.timestamp
            or int(result["baseFeePerGas"], 16) != row.base_fee_per_gas
        ):
            raise ValueError(f"RPC header mismatch at {h}")
        hashes = set(result["transactions"])
        if len(hashes) != row.tx_count:
            raise ValueError(f"RPC roster mismatch at {h}")
        rosters[h] = hashes
    return rosters


def reconstruct_day(directory, day, blocks, *, nonbinding=False):
    """Use same-day hash-unique archives, as validated by the original full audits."""
    audit = json.loads((directory / "full_audit.json").read_bytes())
    archive = directory / f"{day}.csv.zip"
    if (
        audit["scope"] != "full_day"
        or audit["day"] != day
        or audit["archive_sha256"] != sha256(archive)
    ):
        raise ValueError(f"Input provenance failure for {day}")
    counts = audit["counts"]
    if any(counts[key] for key in ("duplicate_hash", "wrong_or_missing_chain", "invalid_hash")):
        raise ValueError("Input day needs hash reconciliation")
    rosters = _rosters(directory, blocks)
    matched = pd.Series(0, index=blocks.index, dtype="int64")
    hashes_checked = 0
    collected = []
    columns = [
        "included_at_block_height",
        "included_block_timestamp_ms",
        "timestamp_ms",
        "gas",
        "tx_type",
        "gas_tip_cap",
        "gas_fee_cap",
        "hash",
    ]
    options = csv.ConvertOptions(
        include_columns=columns,
        column_types={k: pa.string() if k == "hash" else pa.int64() for k in columns},
    )
    with ZipFile(archive) as zipped, zipped.open(f"{day}.csv") as stream:
        reader = csv.open_csv(
            stream, read_options=csv.ReadOptions(block_size=8 << 20), convert_options=options
        )
        for batch in reader:
            rows = batch.to_pandas()
            height = rows.included_at_block_height
            header_ms = height.map(blocks.timestamp) * 1000
            # Only rows available by decision time, anchored to their actual closed block.
            rows = rows[
                (header_ms == rows.included_block_timestamp_ms)
                & (rows.timestamp_ms <= header_ms + 1000)
            ]
            for h, group in rows[rows.included_at_block_height.isin(rosters)].groupby(
                "included_at_block_height"
            ):
                if not set(group["hash"]) <= rosters[h]:
                    raise ValueError(f"Inclusion disagrees with archived roster at {h}")
                hashes_checked += len(group)
            if rows[["tx_type", "gas"]].isna().any().any():
                raise ValueError("Incomplete transaction classification")
            matched = matched.add(
                rows.groupby("included_at_block_height").size(), fill_value=0
            ).astype("int64")
            simple = rows[(rows.tx_type == 2) & (rows.gas == 21000)]
            if simple.empty:
                continue
            caps = simple[["gas_fee_cap", "gas_tip_cap"]]
            if caps.isna().any().any() or (simple.gas_tip_cap > simple.gas_fee_cap).any():
                raise ValueError("Invalid type-2 comparable fee fields")
            base = simple.included_at_block_height.map(blocks.base_fee_per_gas)
            tips = np.minimum(simple.gas_tip_cap, simple.gas_fee_cap - base)
            if (tips < 0).any() or (tips % 1 != 0).any():
                raise ValueError("Invalid effective tip for included comparable")
            if nonbinding:
                tips = tips[tips == simple.gas_tip_cap]
            collected.append(
                pd.DataFrame(
                    {
                        "h": simple.loc[tips.index, "included_at_block_height"],
                        "tip": tips.astype("int64"),
                    }
                )
            )
    if (matched > blocks.tx_count).any():
        raise ValueError("More identified transactions than canonical transactions")
    sorted_rows = (
        pd.concat(collected).sort_values("tip") if collected else pd.DataFrame(columns=["h", "tip"])
    )
    grouped = sorted_rows.groupby("h").indices
    tips = sorted_rows.tip.to_numpy()
    result = []
    for h, block in blocks.iterrows():
        observed = tips[grouped[h]] if h in grouped else ()
        missing = int(block.tx_count - matched[h])
        record = {
            "parent_height": h,
            "source_day": day,
            "tx_count": int(block.tx_count),
            "tx_matched": int(matched[h]),
            "tip_sample_n": len(observed),
            "rpc_roster": h in rosters,
        }
        for p in PERCENTILES:
            estimate = _quantile(observed, p)
            lo = _quantile(observed, p, extra_low=missing)
            hi = _quantile(observed, p, extra_high=missing)
            record[f"p{p}_exact_wei"] = lo if len(observed) and lo == hi else None
            record[f"p{p}_sample_wei"] = estimate
        result.append(record)
    return pd.DataFrame(result), {
        "day": day,
        "archive_sha256": audit["archive_sha256"],
        "rpc_rosters": len(rosters),
        "matched_rpc_hashes": hashes_checked,
    }


def forward_quotes(frame):
    frame = frame.sort_values("parent_height").reset_index(drop=True).copy()
    if frame.parent_height.duplicated().any():
        raise ValueError("Duplicate parent")
    for p in PERCENTILES:
        for input_kind, output_kind in [("exact", ""), ("sample", "observed_")]:
            column = f"p{p}_{input_kind}_wei"
            frame[column] = frame[column].astype("Int64")
            valid = frame[column].notna()
            frame[f"p{p}_{output_kind}source_height"] = (
                frame.parent_height.where(valid).ffill().fillna(-1).astype("int64")
            )
            frame[f"p{p}_{output_kind}wei"] = frame[column].ffill().fillna(0).astype("int64")
    return frame


def reconstruct(root, output, *, nonbinding=False):
    headers = load_paper_blocks(root).set_index("block_number")
    cache = output / "rolling"
    cache.mkdir(exist_ok=True, parents=True)
    (output / "cohort").mkdir(exist_ok=True, parents=True)
    days, manifests = [], []
    for day in DAYS:
        directory = (
            root
            / "outputs/control_exp"
            / ("mempool_pilot" if day == date(2026, 7, 19) else "phase7_6/days")
            / day.isoformat()
        )
        start = pd.Timestamp(day, tz="UTC").timestamp()
        blocks = headers.loc[headers.timestamp.between(start, start + 86400, inclusive="left")]
        daily, manifest = reconstruct_day(directory, day.isoformat(), blocks, nonbinding=nonbinding)
        daily.to_parquet(cache / f"{day}.parquet", index=False)
        days.append(daily)
        manifests.append(manifest)
    quotes = forward_quotes(pd.concat(days, ignore_index=True))
    quotes.to_parquet(output / "cohort/priority.parquet", index=False)
    (cache / "provenance.json").write_text(json.dumps(manifests, indent=2) + "\n")
    return quotes


def policy_rows(heights, quotes, heads):
    """For each origin query only predictions and closed-parent prices at reached heights."""
    heights = np.asarray(heights, dtype=np.int64)
    first = int(heads.parent_block.iloc[0])
    if not np.all(np.diff(heads.parent_block) == 1) or np.any(heights < first):
        raise ValueError("Heads do not span consecutive parent heights")
    predictions = {
        k: (heads[f"action_k{k}"].fillna(-2).to_numpy(dtype=np.int8) + 1) for k in (5, 4, 3, 2)
    }
    steps = rolling_offsets(predictions, heights - first)
    submit = heights + steps - 1
    source = quotes.set_index("parent_height")
    if not source.index.is_unique:
        raise ValueError("Multiple quotations for the same parent")
    rows = pd.DataFrame({"origin": heights, "submit_step": steps, "submit_parent": submit})
    for p in PERCENTILES:
        for kind in ("", "observed_"):
            for suffix in ("wei", "source_height"):
                column = f"p{p}_{kind}{suffix}"
                rows[f"tip_{column}"] = source.loc[submit, column].to_numpy()
                if p == 50:
                    rows[f"immediate_{column}"] = source.loc[heights, column].to_numpy()
    return rows


def actions(root, output, heights=None):
    quotes = pd.read_parquet(output / "cohort/priority.parquet")
    episodes = pd.read_parquet(output / "cohort/episodes.parquet").set_index("parent_height")
    if heights is None:
        heights = episodes.index.to_numpy()
    heads = load_kairos_actions(root, root / "outputs/control_exp/paper_timing")
    rows = policy_rows(heights, quotes, heads)
    archive = pd.read_parquet(
        root / "outputs/control_exp/paper_timing/timing_decisions.parquet",
        columns=["parent_height", "kairos_rolling"],
    ).set_index("parent_height")
    if not np.array_equal(rows.submit_step, archive.loc[heights, "kairos_rolling"]):
        raise ValueError("Replayed offsets differ from the historical archive")
    rows.to_parquet(output / "rolling_actions.parquet", index=False)
    penalty_file = root / "outputs/control_exp/mempool_pilot/2026-07-19/phase7_1/penalty.json"
    cap = np.floor(json.loads(penalty_file.read_text())["M_wei"])
    coverage = []
    for split, records in rows.groupby(episodes.loc[heights, "split"].to_numpy()):
        for p in PERCENTILES:
            age = records.submit_parent - records[f"tip_p{p}_source_height"]
            cold = records[f"tip_p{p}_source_height"] < 0
            lag = age[~cold]
            coverage.append(
                dict(
                    split=split,
                    percentile=p,
                    origins=len(records),
                    latest_exact=int((age == 0).sum()),
                    prior=int((lag > 0).sum()),
                    cold=int(cold.sum()),
                    latest_observed=int(
                        (records.submit_parent == records[f"tip_p{p}_observed_source_height"]).sum()
                    ),
                    age_median=lag.median(),
                    age_p90=lag.quantile(0.9),
                    age_max=lag.max(),
                    clipped_primary_M=int((records[f"tip_p{p}_wei"] > cap).sum()),
                )
            )
    pd.DataFrame(coverage).to_csv(output / "rolling/coverage.csv", index=False)
    return rows


def cap_audit(root, output):
    """Change only the source population to validate the effect of binding historical caps."""
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as work:
        restricted = reconstruct(root, Path(work), nonbinding=True).set_index("parent_height")
    full = pd.read_parquet(output / "cohort/priority.parquet").set_index("parent_height")
    rows = pd.read_parquet(output / "rolling_actions.parquet")
    episodes = pd.read_parquet(output / "cohort/episodes.parquet").set_index("parent_height")
    rows["split"] = episodes.loc[rows.origin, "split"].to_numpy()
    rows["tip_p50_nonbinding_wei"] = restricted.loc[rows.submit_parent, "p50_wei"].to_numpy()
    rows["tip_p50_nonbinding_source_height"] = restricted.loc[
        rows.submit_parent, "p50_source_height"
    ].to_numpy()
    rows[
        [
            "origin",
            "split",
            "submit_step",
            "tip_p50_wei",
            "tip_p50_nonbinding_wei",
            "tip_p50_nonbinding_source_height",
        ]
    ].to_parquet(output / "rolling/cap_sensitivity.parquet", index=False)
    results = []
    for split, g in rows.groupby("split"):
        days = episodes.loc[g.origin, "day"].unique()
        totals = full.loc[full.source_day.isin(days), "tip_sample_n"]
        n = restricted.loc[totals.index, "tip_sample_n"].sum()
        diff = g.tip_p50_nonbinding_wei - g.tip_p50_wei
        results.append(
            dict(
                split=split,
                matched_comparables=totals.sum(),
                binding=totals.sum() - n,
                origins=len(g),
                changed_quotes=int((diff != 0).sum()),
                mean_offer_delta_wei=diff.mean(),
                median_offer_delta_wei=diff.median(),
                mean_abs_offer_delta_wei=diff.abs().mean(),
            )
        )
    pd.DataFrame(results).to_csv(output / "rolling/cap_sensitivity.csv", index=False)


def verify(root, output):
    from shutil import copyfile
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as name:
        work = Path(name)
        fresh = reconstruct(root, work)
        copyfile(output / "cohort/episodes.parquet", work / "cohort/episodes.parquet")
        replayed = actions(root, work)
        files = [
            *sorted((work / "rolling").glob("*")),
            work / "cohort/priority.parquet",
            work / "rolling_actions.parquet",
        ]
        identical = {
            str(p.relative_to(work)): sha256(p) == sha256(output / p.relative_to(work))
            for p in files
        }
        if not all(identical.values()):
            raise ValueError(f"Reconstruction differs: {identical}")
    receipt = {
        "identical_parent_rows": len(fresh),
        "identical_episode_actions": len(replayed),
        "identical_files": identical,
        "priority_sha256": sha256(output / "cohort/priority.parquet"),
        "actions_sha256": sha256(output / "rolling_actions.parquet"),
        "code_sha256": sha256(Path(__file__)),
    }
    (output / "rolling/reproducibility.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["quotes", "actions", "cap-audit", "verify"])
    task = parser.parse_args()
    root = Path(__file__).resolve().parents[4]
    output = root / "outputs/control_exp/end_to_end"
    if task.stage == "quotes":
        reconstruct(root, output)
    elif task.stage == "actions":
        actions(root, output)
    elif task.stage == "cap-audit":
        cap_audit(root, output)
    else:
        verify(root, output)
