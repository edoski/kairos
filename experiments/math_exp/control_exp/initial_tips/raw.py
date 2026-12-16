"""Offline initial offers. Rebuild all pending hashes, then resolve only exact hash outcomes."""

import gzip
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import polars as pl

from ..mempool_audit import sha256
from ..mempool_replay import MempoolReplay, ObservedTx
from ..version_validation.history_sources import BASE, FIELDS, batches, directory, rpc_inputs

DAYS = ("2026-07-20", "2026-07-21")
CONFIG = dict(latency_ms=1000, ttl_ms=7_200_000, warmup_ms=7_200_000)
KEY = ["sender", "nonce"]
RENAME = {
    "hash": "tx_hash",
    "from": "sender",
    "timestamp_ms": "observed_ms",
    "gas_tip_cap": "tip_cap",
    "gas_fee_cap": "fee_cap",
}


def _archive(day, files):
    d = directory(day)
    audit = d / "full_audit.json"
    files[str(audit)] = sha256(audit)
    meta = json.loads(audit.read_bytes())
    path = d / f"{day}.csv.zip"
    files[str(path)] = sha256(path)
    counts = meta["counts"]
    assert meta["day"] == day and meta["scope"] == "full_day"
    assert files[str(path)] == meta["archive_sha256"]
    assert not any(
        counts[k]
        for k in (
            "duplicate_hash",
            "wrong_or_missing_chain",
            "invalid_hash",
            "invalid_sender",
            "timestamp_outside_day_or_missing",
        )
    )
    return path, counts["rows"]


def _read(path):
    for frame in batches(path, FIELDS):
        assert (frame["chain_id"] == 1).all()
        yield (
            frame.with_columns(
                (pl.col("from") == pl.col("to")).alias("self_transfer"),
                (pl.col("value") == "0").alias("zero_value"),
            )
            .drop("to", "value", "gas_price", "chain_id")
            .rename(RENAME)
        )


def _align(raw, blocks, rosters):
    """Match height AND timestamp. Reconcile positive evidence against complete RPC rosters."""
    reported = raw["included_at_block_height"].fill_null(0).to_numpy()
    idx = reported - blocks.index[0]
    time = blocks.timestamp.to_numpy()[idx.clip(0, len(blocks) - 1)] * 1000
    aligned = (idx >= 0) & (idx < len(blocks))
    aligned &= time == raw["included_block_timestamp_ms"].fill_null(0).to_numpy()
    feed = np.where(aligned, reported, 0)
    lookup = {tx: h for h, roster in rosters.items() for tx in roster}
    assert len(lookup) == sum(map(len, rosters.values()))
    hit = raw.select("tx_hash").with_row_index().filter(pl.col("tx_hash").is_in(list(lookup)))
    rpc = np.zeros(len(raw), dtype=np.int64)
    rpc[hit["index"].to_numpy()] = [lookup[x] for x in hit["tx_hash"]]
    assert not ((feed > 0) & ((rpc > 0) | np.isin(feed, list(rosters))) & (feed != rpc)).any()
    h = np.maximum(feed, rpc)
    count = np.bincount(h[h > 0] - blocks.index[0], minlength=len(blocks))
    assert np.all(count <= blocks.tx_count.to_numpy())
    return raw.with_columns(pl.Series("winner_height", h)), {
        "unaligned_nonzero_heights": int(((reported > 0) & ~aligned).sum()),
        "matched_rpc": len(hit),
        "rpc_added": int(((rpc > 0) & (feed == 0)).sum()),
        "header_aligned": int(aligned.sum()),
    }


def _replay(raw, blocks, start):
    rows = raw.select(ObservedTx._fields).sort("observed_ms")
    assert not any(rows.null_count().row(0))
    mined = (
        raw.filter(pl.col("winner_height") > 0)
        .select("winner_height", "tx_hash", "sender", "nonce")
        .sort("winner_height")
    )
    assert not mined.select(KEY).is_duplicated().any()
    clock = (blocks.timestamp * 1000).to_dict()
    return MempoolReplay(
        ((row[3], ObservedTx(*row)) for row in rows.iter_rows()),
        ((clock[row[0]], row) for row in mined.iter_rows()),
        start_ms=start,
        **CONFIG,
    )


def _risk(state, blocks, origins, snapshots):
    records, checks = [], []
    for h in origins:
        previous = int(blocks.at[h - 1, "cutoff_ms"])
        now = int(blocks.at[h, "cutoff_ms"])
        base = int(blocks.at[h, "next_base_wei"])
        assert now < blocks.at[h + 1, "timestamp"] * 1000
        assert base == blocks.at[h + 1, "base_wei"]
        stats = state.advance(int(h), int(blocks.at[h, "timestamp"]) * 1000)
        assert stats["warmup_complete"] and stats["cutoff_ms"] == now
        for field in ("observed_hashes", "sender_nonce_groups", "type2_hashes", "cutoff_ms"):
            assert stats[field] == snapshots[h][field], (
                h,
                field,
                stats[field],
                snapshots[h][field],
            )
        bound = base
        for _ in range(4):
            bound += max(bound * 2501 // 20_000, 1)
        n = clipped = invalid = contested = 0
        start = len(records)
        for tx in state.pending.values():
            if tx.tx_type != 2 or tx.gas != 21000:
                continue
            versions = len(state.groups[tx.sender][tx.nonce])
            assert tx.tip_cap <= tx.fee_cap
            ok = tx.fee_cap >= base
            limited = ok and tx.fee_cap - base < tx.tip_cap
            n += 1
            invalid += not ok
            clipped += limited
            contested += versions > 1
            if tx.observed_ms <= previous:
                continue
            floor = state.nonce_floor.get(tx.sender)
            status = "no_anchor"
            if floor is not None:
                gap = floor
                while gap in state.groups[tx.sender]:
                    gap += 1
                status = "contiguous_lower_bound" if tx.nonce < gap else "after_observed_gap"
            records.append(
                dict(
                    parent_height=h,
                    cutoff_ms=now,
                    **tx._asdict(),
                    age_ms=now - tx.observed_ms,
                    fee_admissible=ok,
                    clipped=limited,
                    effective_tip_wei=min(tx.tip_cap, tx.fee_cap - base) if ok else None,
                    wide_cap=tx.fee_cap - tx.tip_cap >= bound,
                    nonce_status=status,
                    nonce_lower_bound=floor,
                    same_nonce_hashes=versions,
                    next_base_wei=base,
                )
            )
        checks.append(
            dict(
                **stats,
                type2_gas21000=n,
                ineligible_cap=invalid,
                clipped=clipped,
                contested_hashes=contested,
                first_cutoff=len(records) - start,
            )
        )
    rows = pd.DataFrame(records)
    assert rows.tx_hash.is_unique and rows.age_ms.between(0, CONFIG["ttl_ms"] - 1).all()
    rows["effective_tip_wei"] = pd.array([r["effective_tip_wei"] for r in records], dtype="Int64")
    return rows, pd.DataFrame(checks)


def _prior_day(path, keys, expected):
    # Identity only. 'sources' has no source-specific timestamp and cannot serve as a covariate.
    old, count = [], 0
    for part in batches(path, ["from", "nonce"]):
        count += len(part)
        old.append(part.rename({"from": "sender"}).join(keys, on=KEY, how="semi"))
    assert count == expected
    return set(pl.concat(old).unique().iter_rows())


def _versions(rows, events, previous, blocks, rosters):
    """No future version, including a mined replacement, participates in the initial flag."""
    rivals = defaultdict(list)
    winners = {}
    multi = events.filter(events.select(KEY).is_duplicated())
    for sender, nonce, tx, t, height in multi.select(
        *KEY, "tx_hash", "observed_ms", "winner_height"
    ).iter_rows():
        key = sender, nonce
        rivals[key].append((t, tx))
        if height:
            assert key not in winners
            winners[key] = (height, tx)
    fields = ["tx_hash", "data_size", "self_transfer", "zero_value", "winner_height"]
    rows = rows.merge(
        events.select(fields).to_pandas(), on="tx_hash", validate="one_to_one", how="left"
    )
    assert rows.winner_height.notna().all()
    records = []
    for row in rows.itertuples():
        key = row.sender, row.nonce
        end = blocks.at[row.parent_height + 1, "cutoff_ms"]
        others = [t for t, tx in rivals.get(key, ()) if tx != row.tx_hash]
        prior = sum(t <= row.cutoff_ms for t in others)
        assert prior >= row.same_nonce_hashes - 1
        height, tx = winners.get(key, (0, None))
        rival = height if tx != row.tx_hash else 0
        h = row.parent_height
        own = row.winner_height
        assert not (own and rival) and not (0 < own <= h or 0 < rival <= h)
        complete = h + 1 in rosters
        if own == h + 1:
            assert row.fee_admissible
            y, basis = 1.0, "roster_hit" if complete else "feed_hit"
        elif rival == h + 1:
            y, basis = 0.0, "other_won"
        elif complete:
            y, basis = 0.0, "roster_miss"
        elif own > h + 1:
            y, basis = 0.0, "own_later"
        elif rival > h + 1:
            y, basis = 0.0, "rival_later"
        elif not row.fee_admissible:
            y, basis = 0.0, "ineligible_cap"
        else:
            y, basis = np.nan, "unknown"
        if complete:
            assert int(y) == int(row.tx_hash in rosters[h + 1])
        records.append(
            dict(
                previous_day=key in previous,
                prior_alternatives=prior,
                initial=not prior and key not in previous,
                timestamp_tie=row.observed_ms in others,
                alternative=any(row.cutoff_ms < t <= end for t in others),
                other_won=rival == h + 1,
                rival_height=rival,
                y=y,
                basis=basis,
                roster=complete,
            )
        )
    rows = pd.concat([rows, pd.DataFrame(records)], axis=1)
    assert not rows[rows.initial].duplicated(KEY).any()
    return rows


def extract(day, origins, dest):
    """Build one fresh checkpoint under dest. Caller supplies a July day and ordered origins."""
    if day not in DAYS or not __debug__:
        raise ValueError("Only 20/21 July 2026 with assertions enabled")
    files = {}
    d = directory(day)
    archive, n = _archive(day, files)
    prev, nprev = _archive("2026-07-19" if day == DAYS[0] else DAYS[0], files)
    cohort = BASE / "end_to_end/cohort"
    state_path = d / "states.jsonl.gz"
    plan = d / "extension_complete.json"
    for path in (
        cohort / "blocks.parquet",
        cohort / "manifest.json",
        plan,
        state_path,
        *sorted(d.glob("phase3_rpc_*.json")),
        *sorted(d.glob("rpc_*.json")),
    ):
        files[str(path)] = sha256(path)
    assert (
        files[str(cohort / "blocks.parquet")]
        == json.loads((cohort / "manifest.json").read_bytes())["blocks_with_priority_sha256"]
    )
    extension = json.loads(plan.read_bytes())
    assert extension["plan"]["config"] == CONFIG
    assert files[str(state_path)] == extension["sha256"][state_path.name]
    with gzip.open(state_path, "rt") as f:
        snapshots = {r["parent_height"]: r for r in map(json.loads, f)}
    blocks = pd.read_parquet(cohort / "blocks.parquet", filters=[("day", "==", day)]).set_index(
        "parent_height"
    )
    assert (np.diff(blocks.index) == 1).all() and (np.diff(origins) > 0).all()
    assert blocks.cutoff_ms.eq(blocks.timestamp * 1000 + CONFIG["latency_ms"]).all()
    assert blocks.loc[origins, "warmup_complete"].all() and origins[-1] + 5 <= blocks.index[-1]
    rosters = rpc_inputs([day], blocks)[0]
    rpc_n = len(rosters)
    rosters.update({h: set() for h in blocks.index[blocks.tx_count.eq(0)]})
    assert set(extension["plan"]["targets"]).issubset(rosters)
    raw = pl.concat(_read(archive))
    assert len(raw) == n
    raw, audit = _align(raw, blocks, rosters)
    midnight = int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)
    state = _replay(raw, blocks, midnight)
    rows, parents = _risk(state, blocks, origins, snapshots)
    del state
    keys = pl.from_pandas(rows[KEY]).unique()
    events = raw.join(keys, on=KEY, how="semi")
    del raw
    previous = _prior_day(prev, keys, nprev)
    rows = _versions(rows, events, previous, blocks, rosters)
    parents["roster"] = (parents.parent_height + 1).isin(rosters)
    parents["raw_child_hashes"] = (parents.parent_height + 1).map(blocks.tx_count)
    for field in ("initial", "previous_day", "alternative", "other_won"):
        parents[field] = (
            parents.parent_height.map(rows.groupby("parent_height")[field].sum())
            .fillna(0)
            .astype(int)
        )
    parents["unresolved"] = (
        parents.parent_height.map(rows[rows.y.isna()].groupby("parent_height").size())
        .fillna(0)
        .astype(int)
    )
    assert parents.first_cutoff.sum() == len(rows)
    rows.to_parquet(dest / "risk.parquet", index=False)
    parents.to_csv(dest / "parents.csv", index=False)
    report = dict(
        day=day,
        inputs=files,
        config=CONFIG,
        raw_rows=n,
        previous_day_rows=nprev,
        rpc_rosters=rpc_n,
        complete_children=int(parents.roster.sum()),
        checked_parents=len(parents),
        risk=len(rows),
        initial=int(rows.initial.sum()),
        labels=rows.basis.value_counts().to_dict(),
        **audit,
    )
    (dest / "sources.json").write_text(json.dumps(report, indent=2) + "\n")
