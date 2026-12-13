"""Offline-only source projection for one chain across the sixteen July archives."""

import hashlib
import json
from pathlib import Path
from tempfile import gettempdir
from zipfile import ZipFile

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.csv as csv

from ..end_to_end.cohort import DAYS
from ..mempool_audit import sha256

BASE = Path("outputs/control_exp")
OUT = BASE / "version_validation/histories"
FIELDS = [
    "chain_id",
    "from",
    "nonce",
    "hash",
    "timestamp_ms",
    "gas_tip_cap",
    "gas_fee_cap",
    "gas",
    "gas_price",
    "tx_type",
    "to",
    "value",
    "data_size",
    "included_at_block_height",
    "included_block_timestamp_ms",
]
STRINGS = {"from", "hash", "to", "value"}


def directory(day):
    if day not in DAYS:
        raise ValueError(f"Outside the July allowlist: {day}")
    return BASE / ("mempool_pilot" if day == "2026-07-19" else "phase7_6/days") / day


def batches(archive, fields):
    with ZipFile(archive) as z, z.open(archive.stem) as f:
        parser = csv.open_csv(
            f,
            read_options=csv.ReadOptions(block_size=8 << 20, use_threads=False),
            convert_options=csv.ConvertOptions(
                include_columns=fields,
                column_types={k: pa.string() if k in STRINGS else pa.int64() for k in fields},
            ),
        )
        for data in parser:
            yield pl.from_arrow(data)


def raw_versions(days, extra_keys):
    # Hashes are only a prefilter. The final grouping uses the exact three on-wire fields.
    archives, audits, arrays = [], [], []
    cached = Path(gettempdir()) / "kairos-july-version-inputs"
    cached.mkdir(exist_ok=True)
    for day in days:
        d = directory(day)
        a = json.loads((d / "full_audit.json").read_bytes())
        archive = d / f"{day}.csv.zip"
        digest = sha256(archive)
        if digest != a["archive_sha256"] or any(
            a["counts"][x]
            for x in [
                "wrong_or_missing_chain",
                "invalid_sender",
                "duplicate_hash",
                "timestamp_outside_day_or_missing",
            ]
        ):
            raise ValueError(f"Input integrity: {day}")
        key_file = cached / f"{pl.__version__}-{digest}.npy"
        if not key_file.exists():
            parts = [
                b.select(pl.struct(["chain_id", "from", "nonce"]).hash(seed=2026))
                .to_numpy()
                .ravel()
                for b in batches(archive, ["chain_id", "from", "nonce"])
            ]
            with key_file.with_suffix(".tmp").open("wb") as f:
                np.save(f, np.concatenate(parts))
            key_file.with_suffix(".tmp").replace(key_file)
        keys = np.load(key_file, mmap_mode="r")
        if len(keys) != a["counts"]["rows"]:
            raise ValueError(f"Incomplete index: {day}")
        archives.append(archive)
        arrays.append(keys)
        audits.append(
            dict(
                day=day,
                archive_sha256=digest,
                archive_bytes=archive.stat().st_size,
                raw_rows=len(keys),
                daily_multi_groups=a["counts"]["sender_nonce_multiple_hash_groups"],
            )
        )
    key, n = np.unique(np.concatenate(arrays), return_counts=True)
    selected = key[n > 1]
    if len(extra_keys):
        extra = (
            pl.DataFrame(extra_keys)
            .select(pl.struct(["chain_id", "from", "nonce"]).hash(seed=2026))
            .to_numpy()
        )
        selected = np.union1d(selected, extra.ravel())
    # One checkpoint per archive and selected key set. The CSV parser never leaves July.
    tag = hashlib.sha256(selected.tobytes()).hexdigest()[:20]
    tables = []
    for day, archive, keys, a in zip(days, archives, arrays, audits, strict=True):
        fpath = cached / f"v2-{pl.__version__}-{a['archive_sha256']}-{tag}.parquet"
        if not fpath.exists():
            keep = np.isin(keys, selected, kind="sort")
            offset, rows = 0, []
            for part in batches(archive, FIELDS):
                rows.append(part.filter(keep[offset : offset + len(part)]))
                offset += len(part)
            if offset != len(keys):
                raise ValueError("CSV pass lengths disagree")
            pl.concat(rows).write_parquet(fpath.with_suffix(".tmp"))
            fpath.with_suffix(".tmp").replace(fpath)
        tables.append(pl.read_parquet(fpath).with_columns(pl.lit(day).alias("source_day")))
        print(f"Versions projected {day}", flush=True)
    raw = pl.concat(tables).rename(
        {
            "hash": "tx_hash",
            "timestamp_ms": "observed_ms",
            "gas_tip_cap": "q_wei",
            "gas_fee_cap": "fee_cap",
        }
    )
    raw = raw.with_columns(
        pl.concat_str(["from", pl.col("nonce").cast(pl.String)], separator=":").alias("group")
    )
    return raw.to_pandas(use_pyarrow_extension_array=True), audits


def rpc_inputs(days, block_frame, root=Path(".")):
    """Join each receipt to its signed transaction and by-number canonical header."""
    rosters, receipts, extra, roster_day = {}, {}, [], {}
    for day in days:
        d = root / directory(day)
        headers, mined, signed = {}, [], {}
        for path in sorted([*d.glob("phase3_rpc_*.json"), *d.glob("rpc_*.json")]):
            reply = json.loads(path.read_bytes())
            obj = reply.get("result") if isinstance(reply, dict) else None
            if not isinstance(obj, dict):
                continue
            if "transactions" in obj:
                h = int(obj["number"], 16)
                if h not in block_frame.index:
                    continue
                row = block_frame.loc[h]
                hashes = set(obj["transactions"])
                if (int(obj["timestamp"], 16), int(obj["baseFeePerGas"], 16), len(hashes)) != (
                    row.timestamp,
                    row.base_wei,
                    row.tx_count,
                ) or len(hashes) != len(obj["transactions"]):
                    raise ValueError("Header/roster mismatch")
                if h in rosters and rosters[h] != hashes:
                    raise ValueError("Conflicting rosters")
                rosters[h] = hashes
                roster_day[h] = row.day
                body = dict(
                    jsonrpc="2.0", id=1, method="eth_getBlockByNumber", params=[hex(h), False]
                )
                by_number = (
                    "rpc_"
                    + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
                    + ".json"
                )
                if path.name == by_number:
                    headers[h] = obj
            elif "transactionHash" in obj and "gasUsed" in obj:
                mined.append(obj)
            elif "nonce" in obj and "blockHash" in obj and "from" in obj:
                signed[obj["hash"]] = obj
        for r in mined:
            tx = signed[r["transactionHash"]]
            h = int(r["blockNumber"], 16)
            header = headers[h]
            assert tx["blockHash"] == header["hash"] == r["blockHash"]
            assert int(tx["blockNumber"], 16) == h and tx["hash"] in rosters[h]
            assert tx["transactionIndex"] == r["transactionIndex"]
            assert header["transactions"][int(r["transactionIndex"], 16)] == tx["hash"]
            assert int(tx["chainId"], 16) == 1 and int(r["status"], 16) in (0, 1)
            bid, cap = int(tx["maxPriorityFeePerGas"], 16), int(tx["maxFeePerGas"], 16)
            base, price = int(header["baseFeePerGas"], 16), int(r["effectiveGasPrice"], 16)
            gas = int(r["gasUsed"], 16)
            assert price == min(cap, base + bid) and price >= base and 0 < gas <= int(tx["gas"], 16)
            sender, nonce = tx["from"].lower(), int(tx["nonce"], 16)
            extra.append({"chain_id": 1, "from": sender, "nonce": nonce})
            receipts[tx["hash"]] = dict(
                group=f"{sender}:{nonce}",
                confirmed_height=h,
                block_hash=r["blockHash"],
                receipt_gas_used=gas,
                receipt_price_wei_per_gas=price,
                receipt_tip_wei_per_gas=price - base,
                receipt_gas_cost_wei=gas * price,
                receipt_gas_tip_wei=gas * (price - base),
                receipt_status=int(r["status"], 16),
                signed_q=bid,
                signed_cap=cap,
                receipt_source_day=day,
            )
    return rosters, receipts, extra, roster_day
