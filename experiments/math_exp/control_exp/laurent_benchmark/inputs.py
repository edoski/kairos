"""Audit the frozen queue's event clocks and gas/price proxies directly from July ZIPs."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv

from experiments.math_exp.control_exp.end_to_end.cohort import DAYS
from experiments.math_exp.control_exp.mempool_audit import sha256

GAS = 21000
COLUMNS = (
    "timestamp_ms",
    "gas",
    "gas_tip_cap",
    "gas_fee_cap",
    "gas_price",
    "nonce",
    "chain_id",
    "tx_type",
    "included_at_block_height",
    "included_block_timestamp_ms",
)


def event_clocks(seen, height, receipt_time, headers, first):
    """Earliest decision, earliest potential inclusion, archive-consistent confirmation."""
    decision = np.searchsorted(headers + 1000, seen)
    closure = np.searchsorted(headers, seen)
    mined = height - first
    local = mined.clip(0, len(headers) - 1)
    aligned = (mined == local) & (receipt_time == headers[local])
    # The listener cannot identify a nonce as consumed before both observations arrive.
    consumed = np.where(aligned, np.maximum(mined, decision), -1)
    return decision, closure, mined, aligned, consumed


def audit_day(data, dest, day):
    directory = data / ("mempool_pilot" if day == "2026-07-19" else "phase7_6/days") / day
    archive = directory / f"{day}.csv.zip"
    old = json.loads((directory / "full_audit.json").read_text())
    cover = pd.read_csv(data / "end_to_end/cohort/coverage.csv").set_index("day").loc[day]
    digest = sha256(archive)
    if digest != old["archive_sha256"] or digest != cover.archive_sha256:
        raise ValueError(f"{day} ZIP differs from reference")
    headers = pd.read_parquet(
        data / "end_to_end/cohort/blocks.parquet", filters=[("day", "==", day)]
    ).sort_values("parent_height")
    ms = headers.timestamp.to_numpy() * 1000
    np.testing.assert_array_equal(np.diff(headers.parent_height), 1)
    np.testing.assert_array_equal(headers.cutoff_ms, ms + 1000)
    np.testing.assert_array_equal(
        headers.next_base_wei.to_numpy()[:-1], headers.base_wei.to_numpy()[1:]
    )
    base = headers.base_wei.to_numpy()
    count = len(ms)
    by = {
        k: np.zeros(count, dtype="int64")
        for k in (
            "decision_arrivals",
            "block_arrivals",
            "closed_confirmations",
            "used_for_capacity",
            "seen_after_close_before_cutoff",
            "seen_gas_limit",
            "transfer_count",
        )
    }
    floor = np.full(count, np.iinfo(np.int64).max)
    rows = aligned_rows = max_fee = 0
    with ZipFile(archive) as z, z.open(f"{day}.csv") as stream:
        reader = csv.open_csv(
            stream,
            read_options=csv.ReadOptions(use_threads=False, block_size=4 << 20),
            convert_options=csv.ConvertOptions(
                include_columns=list(COLUMNS), column_types={k: pa.int64() for k in COLUMNS}
            ),
        )
        for chunk in reader:
            vals = {k: chunk[k].fill_null(-1).to_numpy() for k in COLUMNS}
            if (
                any(vals[k].min() < 0 for k in COLUMNS[:-2])
                or np.any(vals["chain_id"] != 1)
                or np.any(vals["gas"] < GAS)
            ):
                raise ValueError(f"{day}: invalid required field")
            gas = vals["gas"]
            dynamic = vals["tx_type"] >= 2
            tip = np.where(dynamic, vals["gas_tip_cap"], vals["gas_price"])
            cap = np.where(dynamic, vals["gas_fee_cap"], vals["gas_price"])
            max_fee = max(max_fee, int(cap.max()), int(tip.max()))
            seen = vals["timestamp_ms"]
            arrival, closure, mined, aligned, consumption = event_clocks(
                seen,
                vals["included_at_block_height"],
                vals["included_block_timestamp_ms"],
                ms,
                headers.parent_height.iloc[0],
            )
            for k, clock in [
                ("decision_arrivals", arrival),
                ("block_arrivals", closure),
                ("closed_confirmations", consumption[consumption >= 0]),
            ]:
                by[k] += np.bincount(clock[clock < count], minlength=count)
            observed = aligned & (arrival <= mined)
            m = mined[observed]
            np.add.at(by["used_for_capacity"], m, 1)
            np.add.at(by["seen_after_close_before_cutoff"], m, (seen[observed] > ms[m]).astype(int))
            np.add.at(by["seen_gas_limit"], m, gas[observed])
            np.add.at(by["transfer_count"], m, (gas[observed] == GAS).astype(int))
            np.minimum.at(floor, m, np.minimum(tip[observed], cap[observed] - base[m]))
            aligned_rows += int(aligned.sum())
            rows += len(chunk)
    if rows != old["counts"]["rows"] or max_fee > 2**53 or old["counts"]["duplicate_hash"]:
        raise ValueError(f"{day}: row count, exact price or uniqueness failure")
    table = pd.DataFrame(by)
    table["parent_height"] = headers.parent_height.to_numpy()
    table["floor_wei"] = np.where(table.used_for_capacity > 0, np.maximum(floor, 0), 0)
    covered = table.used_for_capacity.to_numpy() / np.maximum(headers.tx_count.to_numpy(), 1)
    if covered.max() > 1:
        raise ValueError(f"{day}: more same-block confirmed hashes than transactions")
    public_gas = np.rint(headers.gas_used.to_numpy() * covered).astype("int64")
    table["public_capacity"] = (
        headers.gas_limit.to_numpy() - headers.gas_used.to_numpy() + public_gas
    )
    variable = (table.seen_gas_limit - GAS * table.transfer_count).to_numpy()
    ratio = np.divide(public_gas - GAS * table.transfer_count, np.where(variable == 0, 1, variable))
    table["ratio_ppm"] = np.rint(
        np.where(variable == 0, 1, np.clip(ratio, 0, 1)) * 1_000_000
    ).astype("int64")
    if not table.public_capacity.between(0, headers.gas_limit.to_numpy()).all():
        raise ValueError("Capacity proxy exceeds physical limits")
    path = dest / f"blocks_{day}.parquet"
    table.to_parquet(path.with_suffix(".tmp"), index=False)
    path.with_suffix(".tmp").replace(path)
    record = dict(
        day=day,
        split=cover.split,
        rows=rows,
        blocks=count,
        origins=int(cover.origins),
        aligned_same_day=aligned_rows,
        capacity_matches=int(table.used_for_capacity.sum()),
        matches_seen_after_header=int(table.seen_after_close_before_cutoff.sum()),
        mined_total=int(headers.tx_count.sum()),
        max_fee_wei=max_fee,
        raw_bytes=archive.stat().st_size,
        raw_sha256=digest,
        parsed_sha256=sha256(path),
        donor_windows=100,
        horizon=5,
    )
    result = dest / f"raw_{day}.json"
    result.with_suffix(".tmp").write_text(json.dumps(record, indent=2) + "\n")
    result.with_suffix(".tmp").replace(result)
    print(day, rows, flush=True)
    return record


def main(root, days, resume=False):
    data = root / "outputs/control_exp"
    dest = data / "laurent_benchmark/inputs"
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    for day in days:
        cache = dest / f"raw_{day}.json"
        if resume and cache.exists():
            old = json.loads(cache.read_text())
            directory = data / ("mempool_pilot" if day == "2026-07-19" else "phase7_6/days") / day
            if old["raw_sha256"] == sha256(directory / f"{day}.csv.zip") and old[
                "parsed_sha256"
            ] == sha256(dest / f"blocks_{day}.parquet"):
                records.append(old)
                continue
        records.append(audit_day(data, dest, day))
    if list(days) == list(DAYS):
        pd.DataFrame(records).to_csv(dest / "daily.csv", index=False)


def verify_market(root):
    """Independent integer streaming extraction must reproduce all three simulator proxies."""
    from experiments.math_exp.control_exp.end_to_end.laurent import day_inputs

    data = root / "outputs/control_exp"
    dest = data / "laurent_benchmark/inputs"
    verified = []
    for day in DAYS[-3:]:
        blocks = (
            pd.read_parquet(data / "end_to_end/cohort/blocks.parquet", filters=[("day", "==", day)])
            .sort_values("parent_height")
            .reset_index(drop=True)
        )
        folder = data / ("mempool_pilot" if day == "2026-07-19" else "phase7_6/days") / day
        tx, market, actual = day_inputs(day, blocks, folder / f"{day}.csv.zip")
        inputs = pd.read_parquet(dest / f"blocks_{day}.parquet")
        np.testing.assert_array_equal(inputs.parent_height, blocks.parent_height)
        np.testing.assert_array_equal(
            inputs[["public_capacity", "floor_wei", "ratio_ppm"]], market[:, 4:7]
        )
        np.testing.assert_array_equal(
            inputs.decision_arrivals, np.bincount(tx[:, 5], minlength=len(blocks))[: len(blocks)]
        )
        np.testing.assert_array_equal(
            inputs.block_arrivals, np.bincount(tx[:, 8], minlength=len(blocks))[: len(blocks)]
        )
        verified.append(dict(day=day, headers=len(blocks), arrivals=len(tx), verified=True))
        del tx, market, actual
    (dest / "verified_market.json").write_text(json.dumps(verified, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd())
    cli.add_argument("--days", nargs="+", choices=DAYS, default=DAYS)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--verify-market", action="store_true")
    args = cli.parse_args()
    if args.verify_market:
        verify_market(args.root)
    else:
        main(args.root, args.days, args.resume)
