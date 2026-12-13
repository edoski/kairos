"""Reconstruct nonce episodes and factual cutoff risk sets from allowlisted public observations."""

import argparse

import numpy as np
import pandas as pd

from .history_sources import BASE, DAYS, OUT, raw_versions, rpc_inputs

NULLABLE = [
    "fee_cap",
    "q_wei",
    "gas_price",
    "gas",
    "tx_type",
    "data_size",
    "nonce",
    "included_at_block_height",
    "included_block_timestamp_ms",
]


def versions_and_episodes(raw, blocks, rosters, receipts):
    for col in NULLABLE:
        raw[col] = raw[col].astype("Int64")
    for col in ["group", "tx_hash", "to", "from", "value", "source_day"]:
        raw[col] = raw[col].astype("string")
    raw["observed_ms"] = raw.observed_ms.astype("int64")
    raw["chain_id"] = raw.chain_id.astype("int64")
    assert set(raw.chain_id.unique()) == {1}
    raw = raw.sort_values(["group", "observed_ms", "tx_hash"]).reset_index(drop=True)
    by_hash = {t: h for h, roster in rosters.items() for t in roster}
    roster_height = raw.tx_hash.map(by_hash).fillna(0).to_numpy("int64")
    h = raw.included_at_block_height.fillna(0)
    matches = h.map(blocks.timestamp).mul(1000).eq(raw.included_block_timestamp_ms).fillna(False)
    reported = h.where(matches, 0).to_numpy("int64")
    if np.any(
        (roster_height != reported)
        & (reported > 0)
        & (np.isin(reported, list(rosters)) | (roster_height > 0))
    ):
        raise ValueError("A reported inclusion contradicts an archived canonical roster")
    raw["confirmed_height"] = np.maximum(roster_height, reported)
    raw["roster_verified_hash"] = roster_height > 0
    raw["winner_basis"] = np.select(
        [raw.tx_hash.isin(receipts), roster_height > 0, reported > 0],
        ["receipt", "roster", "feed_header"],
        default="unknown",
    )
    if raw.tx_hash.duplicated().any():
        dupes = raw[raw.tx_hash.duplicated(keep=False)].groupby("tx_hash")
        if (
            dupes[["group", "q_wei", "fee_cap", "to", "value", "data_size", "gas", "tx_type"]]
            .nunique(dropna=False)
            .max()
            .max()
            > 1
        ):
            raise ValueError("Signed fields differ between observations of one hash")
        if (
            raw[raw.confirmed_height.gt(0)]
            .groupby("tx_hash")
            .confirmed_height.nunique()
            .gt(1)
            .any()
        ):
            raise ValueError("Conflicting inclusion heights on repeated sightings")
        # A later report may resolve a previously unknown inclusion. Merge at hash granularity.
        raw["confirmed_height"] = raw.groupby("tx_hash", sort=False).confirmed_height.transform(
            "max"
        )
        raw.loc[(raw.confirmed_height > 0) & raw.winner_basis.eq("unknown"), "winner_basis"] = (
            "feed_header"
        )
        raw = raw.drop_duplicates("tx_hash")
    keep = raw.group.duplicated(keep=False) | raw.tx_hash.isin(receipts)
    v = raw[keep].copy()
    g = v.groupby("group", sort=False)
    v["rank"] = g.cumcount() + 1
    v["timestamp_tie"] = v.duplicated(["group", "observed_ms"], keep=False)
    v["cancel_pattern"] = (v["from"].eq(v.to) & v.value.eq("0") & v.data_size.eq(0)).fillna(False)
    # A self-transfer without value/data is only a cancellation-shaped replacement when an
    # earlier, different intent was visible. The sender's intention itself is unobserved.
    first_original = v.loc[~v.cancel_pattern].groupby("group").observed_ms.min()
    v["cancel_pattern"] &= v.observed_ms.gt(v.group.map(first_original))
    ep = g.first()[["from", "chain_id", "nonce", "source_day", "observed_ms", "tx_hash"]].rename(
        columns={"observed_ms": "first_seen_ms", "source_day": "first_day", "tx_hash": "first_hash"}
    )
    ep["last_day"] = g.source_day.last()
    ep["versions"] = g.size()
    winners = v[v.confirmed_height.gt(0)]
    if winners.group.duplicated().any():
        raise ValueError("Multiple mined hashes for one chain/sender/nonce")
    w = winners.set_index("group")
    ep = ep.join(
        w[
            [
                "tx_hash",
                "confirmed_height",
                "winner_basis",
                "cancel_pattern",
                "q_wei",
                "fee_cap",
                "tx_type",
            ]
        ].rename(
            columns={
                "tx_hash": "winner_hash",
                "confirmed_height": "winner_height",
                "cancel_pattern": "winner_cancel_pattern",
                "q_wei": "winner_q_wei",
                "fee_cap": "winner_cap_wei",
                "tx_type": "winner_tx_type",
            }
        )
    )
    ep["winner_height"] = ep.winner_height.fillna(0).astype("int64")
    ep["winner_basis"] = ep.winner_basis.fillna("unknown")
    ep["winner_seen_ms"] = w.observed_ms.reindex(ep.index).astype("Int64")
    ep["winner_base_wei_per_gas"] = ep.winner_height.map(blocks.base_wei).astype("Int64")
    ep["winner_timestamp_ms"] = ep.winner_height.map(blocks.timestamp).astype("Int64") * 1000
    # This reconstructs the rate for known type-2 bids; no inference on gas consumed.
    ep["signed_effective_tip_wei_per_gas"] = pd.Series(
        np.minimum(ep.winner_q_wei, ep.winner_cap_wei - ep.winner_base_wei_per_gas), index=ep.index
    ).where(ep.winner_tx_type.eq(2))
    if (ep.signed_effective_tip_wei_per_gas.dropna() < 0).any():
        raise ValueError("Fee cap below canonical base fee on included type 2")
    ep["signed_price_wei_per_gas"] = (
        ep.winner_base_wei_per_gas + ep.signed_effective_tip_wei_per_gas
    )
    fields = [
        "block_hash",
        "receipt_gas_used",
        "receipt_price_wei_per_gas",
        "receipt_tip_wei_per_gas",
        "receipt_gas_cost_wei",
        "receipt_gas_tip_wei",
        "receipt_status",
    ]
    receipt_frame = pd.DataFrame.from_dict(receipts, orient="index")
    if receipts:
        rw = w[w.tx_hash.isin(receipts)]
        for row in rw.itertuples():
            receipt = receipts[row.tx_hash]
            if (row.Index, row.confirmed_height, row.q_wei, row.fee_cap) != tuple(
                receipt[s] for s in ["group", "confirmed_height", "signed_q", "signed_cap"]
            ):
                raise ValueError("Receipt ledger disagrees with observed winner")
        if len(rw) != len(receipts):
            raise ValueError("Missing receipt-backed hash from archive projection")
    for field in fields:
        dtype = "string" if field == "block_hash" else "Int64"
        values = receipt_frame[field].astype(dtype) if receipts else pd.Series(dtype=dtype)
        ep[field] = ep.winner_hash.map(values).astype(dtype)
    paid = ep[ep.receipt_gas_cost_wei.notna()]
    assert len(paid) == len(receipts) and not paid.winner_hash.duplicated().any()
    assert paid.receipt_price_wei_per_gas.eq(paid.signed_price_wei_per_gas).all()
    assert (
        paid.receipt_gas_cost_wei == paid.receipt_gas_used * paid.receipt_price_wei_per_gas
    ).all()
    return v, ep.reset_index()


def features(v, ep, blocks, common):
    # Previous refers to the previous distinct signed observation, never to txpool acceptance.
    seq = v.groupby("group", sort=False)
    lag = (
        seq[
            [
                "tx_hash",
                "observed_ms",
                "q_wei",
                "fee_cap",
                "timestamp_tie",
                "gas",
                "tx_type",
                "to",
                "value",
                "data_size",
            ]
        ]
        .shift()
        .add_prefix("prev_")
    )
    a = v.drop(columns="winner_basis").join(lag)
    a["ambiguous"] = (a.timestamp_tie | a.prev_timestamp_tie.fillna(False)).astype(bool)
    a = a[(a.q_wei.gt(a.prev_q_wei).fillna(False) | a.ambiguous) & a.prev_tx_hash.notna()].copy()
    a = a.rename(
        columns={
            "observed_ms": "new_seen_ms",
            "prev_observed_ms": "prev_seen_ms",
            "prev_tx_hash": "prev_hash",
            "prev_fee_cap": "prev_cap_wei",
        }
    )
    a["same_transfer"] = (
        a.tx_type.eq(2)
        & a.prev_tx_type.eq(2)
        & a.gas.eq(21000)
        & a.prev_gas.eq(21000)
        & a.data_size.eq(0)
        & a.prev_data_size.eq(0)
        & a.to.eq(a.prev_to)
        & a.value.eq(a.prev_value)
    ).fillna(False)
    a = a.merge(
        ep[
            [
                "group",
                "first_seen_ms",
                "first_day",
                "last_day",
                "winner_hash",
                "winner_height",
                "winner_basis",
                "winner_timestamp_ms",
                "winner_seen_ms",
                "winner_cancel_pattern",
            ]
        ],
        on="group",
        validate="many_to_one",
    )
    heights, times = blocks.index.to_numpy(), blocks.cutoff_ms.to_numpy()
    idx = np.searchsorted(times, a.first_seen_ms, side="left") - 1
    in_data = idx >= 0
    ix = np.maximum(idx, 0)
    a["origin_height"] = np.where(in_data, heights[ix], -1)
    a["first_lag_ms"] = np.where(in_data, a.first_seen_ms - times[ix], -1)
    a["common_origin"] = a.origin_height.isin(common) & a.first_seen_ms.lt(
        (a.origin_height + 1).map(blocks.timestamp) * 1000
    )
    a["deadline_height"] = a.origin_height + 5
    i = np.searchsorted(times, a.new_seen_ms, side="left")
    a["first_bump_parent"] = np.where(
        i < len(times), heights[np.minimum(i, len(times) - 1)], heights[-1] + 1
    )
    a["parent_height"] = a.first_bump_parent
    a["action"] = "raise"
    a["next_seen_ms"] = a.tx_hash.map(
        pd.Series(seq.observed_ms.shift(-1).array, index=v.tx_hash)
    ).astype("Int64")
    return a


def label(a, blocks, rosters):
    a = a.copy()
    h, win = a.parent_height, a.winner_height
    a["cutoff_ms"] = h.map(blocks.cutoff_ms).astype("Int64")
    a["day"] = h.map(blocks.day).fillna(a.source_day)
    a["age_ms"] = a.cutoff_ms - a.first_seen_ms
    a["slot"] = h - a.origin_height + 1
    # rank is the number of observed hashes up to the new hash; ties/multiple arrivals are tracked.
    a["eligible"] = (
        a.slot.between(1, 5)
        & a.cutoff_ms.notna()
        & a.origin_height.isin(blocks.index)
        & a.deadline_height.isin(blocks.index)
        & (win.eq(0) | win.gt(h))
        & ~a.ambiguous
        & (a.next_seen_ms.isna() | a.next_seen_ms.gt(a.cutoff_ms))
        & a.q_wei.gt(a.prev_q_wei)
    ).fillna(False)
    a["wide_cap"] = False
    for steps in range(1, 6):
        part = a.slot.eq(steps) & h.isin(blocks.index)
        bound = h[part].map(blocks.next_base_wei).astype("Int64")
        for _ in range(5 - steps):
            bound += np.maximum(bound * 2501 // 20_000, 1)
        a.loc[part, "wide_cap"] = (
            (a.loc[part, "prev_cap_wei"] - a.loc[part, "prev_q_wei"] >= bound)
            & (a.loc[part, "fee_cap"] - a.loc[part, "q_wei"] >= bound)
        ).fillna(False)
    winner = np.select(
        [
            a.winner_cancel_pattern.fillna(False).to_numpy(bool),
            a.winner_hash.eq(a.prev_hash).fillna(False).to_numpy(bool),
            a.winner_hash.eq(a.tx_hash).fillna(False).to_numpy(bool),
        ],
        ["cancel", "old", "new"],
        default="other",
    )
    roster_blocks = set(rosters) | set(blocks.index[blocks.tx_count.eq(0)])
    for name, end in [("1", h + 1), ("5", a.deadline_height)]:
        future = end.gt(h) & end.isin(blocks.index)
        visible_absence = future.copy()
        empty = future.copy()
        for j in range(1, 6):
            check = h + j <= end
            visible_absence &= ~check | (h + j).isin(roster_blocks)
            empty &= ~check | (h + j).map(blocks.tx_count).eq(0)
        within = win.gt(h) & win.le(end) & future
        # A later confirmed nonce consumption proves absence through the requested earlier block.
        strong = a.winner_basis.isin(["receipt", "roster"])
        for suffix, proof in [("", win.gt(0)), ("_strict", strong)]:
            out = np.select(
                [within & proof, (win.gt(end) & proof & future) | empty],
                [winner, "none"],
                default="unknown",
            )
            a["outcome" + name + suffix] = np.where(
                a.ambiguous & np.isin(out, ["old", "new"]), "ambiguous", out
            )
        a["all_visible_absence" + name] = visible_absence & (~within | ~strong)
        # Earliest moment the one-block result is supported by this archive.
        a["evidence" + name + "_ms"] = np.maximum(a.winner_timestamp_ms, a.winner_seen_ms).where(
            win.gt(0), end.map(blocks.timestamp).astype("Int64") * 1000
        )
    a["wait_blocks_from_first"] = (win - a.origin_height).where(win.gt(0)).astype("Int64")
    a["wait_blocks_from_cutoff"] = (win - h).where(win.gt(h)).astype("Int64")
    a["wait_ms_from_first"] = a.winner_timestamp_ms - a.first_seen_ms
    a["wait_ms_from_bump"] = a.winner_timestamp_ms - a.new_seen_ms
    return a


def observations(v, ep, blocks, common, rosters):
    a = features(v, ep, blocks, common)
    a = label(a, blocks, rosters)
    # Right edge includes all hashes sharing the observer's millisecond. Never use lexicographic
    # order to decide who raised or was executable. The hashes remain inspectable in versions.
    # Sorted (group, time) search handles simultaneous arrivals without one Python loop per nonce.
    codes, groups = pd.factorize(v.group, sort=False)
    stamps = np.rec.fromarrays([codes, v.observed_ms.to_numpy("int64")], names=["group", "time"])
    offsets = np.r_[0, np.bincount(codes).cumsum()]

    def observed_counts(frame):
        group = groups.get_indexer(frame.group)
        now = frame.cutoff_ms.fillna(-1).to_numpy("int64")
        before = (frame.parent_height - 1).map(blocks.cutoff_ms).fillna(-1).to_numpy("int64")

        def count(t):
            return (
                stamps.searchsorted(np.rec.fromarrays([group, t], dtype=stamps.dtype), side="right")
                - offsets[group]
            )

        seen = count(now)
        frame["visible_versions"] = seen
        frame["new_versions_since_previous_cutoff"] = seen - count(before)
        return frame

    a = observed_counts(a)
    a["ineligibility"] = np.select(
        [
            a.ambiguous,
            a.cutoff_ms.isna()
            | ~a.deadline_height.isin(blocks.index)
            | ~a.origin_height.isin(blocks.index),
            a.slot.gt(5),
            a.winner_height.gt(0) & a.winner_height.le(a.parent_height),
            a.next_seen_ms.le(a.cutoff_ms).fillna(False).to_numpy(bool),
        ],
        [
            "ambiguous_time",
            "archive_edge",
            "after_deadline",
            "spent_before_cutoff",
            "another_version_already_visible",
        ],
        default="eligible",
    )
    first = a[a.eligible].copy()
    parts = [first]
    for offset in range(1, 5):
        row = first[first.slot + offset <= 5].copy()
        row["parent_height"] += offset
        row["action"] = "hold"
        row = label(row, blocks, rosters)
        parts.append(observed_counts(row[row.eligible].copy()))
    risk = pd.concat(parts, ignore_index=True)
    # Distinct eligible actions at the same cutoff can't both be the latest unchanged offer.
    if risk.duplicated(["group", "parent_height"]).any():
        raise ValueError("Ambiguous cutoff included twice")
    assert risk.visible_versions.eq(risk["rank"]).all()
    assert (
        risk.prev_seen_ms.lt(risk.new_seen_ms).all() and risk.new_seen_ms.le(risk.cutoff_ms).all()
    )
    return a, risk


def run(pilot=False):
    days = DAYS[:1] if pilot else DAYS
    dest = OUT / "pilot" if pilot else OUT
    dest.mkdir(parents=True, exist_ok=True)
    cohort = BASE / "end_to_end/cohort"
    blocks = pd.read_parquet(
        cohort / "blocks.parquet", filters=[("day", "in", list(days))]
    ).set_index("parent_height")
    common = set(
        pd.read_parquet(
            cohort / "episodes.parquet",
            columns=["parent_height"],
            filters=[("day", "in", list(days))],
        ).parent_height
    )
    assert (np.diff(blocks.index) == 1).all()
    rosters, receipts, extra, roster_day = rpc_inputs(days, blocks)
    raw, audits = raw_versions(days, extra)
    historical = BASE / "e2e_validation/histories"
    for record in audits:
        day = record["day"]
        projected = raw[raw.source_day.eq(day)]
        old = pd.read_parquet(
            historical / f"all_alternatives_{day}.parquet",
            columns=["tx_hash", "group", "q_wei", "fee_cap", "observed_ms"],
        )
        # Exactly reproduce every original within-day alternative and its immutable bid units.
        multi = projected[projected.group.duplicated(keep=False)]
        if len(old) != len(multi) or not old.tx_hash.isin(multi.tx_hash).all():
            raise ValueError(f"Original alternative roster changed: {day}")
        matches = old.merge(
            multi, on=["tx_hash", "group", "q_wei", "fee_cap", "observed_ms"], validate="one_to_one"
        )
        if len(matches) != len(multi):
            raise ValueError(f"Original signed bids/time changed: {day}")
        record["original_alternative_versions"] = len(multi)
        record["receipt_hashes"] = sum(r["receipt_source_day"] == day for r in receipts.values())
        record["rosters"] = sum(v == day for v in roster_day.values())
        record["headers"] = int(blocks.day.eq(day).sum())
    v, ep = versions_and_episodes(raw, blocks, rosters, receipts)
    a, risk = observations(v, ep, blocks, common, rosters)
    # Payments exist only once in the episode table, never repeated on cutoff or version rows.
    for name, frame in [("versions", v), ("episodes", ep), ("raises", a), ("risk", risk)]:
        frame.to_parquet(dest / f"{name}.tmp", index=False)
        (dest / f"{name}.tmp").replace(dest / f"{name}.parquet")
    pd.DataFrame(audits).to_csv(dest / "inventory.csv", index=False)
    eligible = risk[risk.action.eq("raise") & risk.common_origin & risk.same_transfer]
    summary = (
        eligible.groupby(["day", "outcome5", "winner_basis"], dropna=False)
        .agg(
            actions=("group", "size"),
            episodes=("group", "nunique"),
            parents=("parent_height", "nunique"),
        )
        .reset_index()
    )
    summary.to_csv(dest / "factual_outcomes.csv", index=False)
    # A compact extract of the *same* unique ledger, with exact integer values for inspection.
    paid = ep[ep.receipt_gas_cost_wei.notna()].copy()
    paid[
        [
            "group",
            "versions",
            "winner_hash",
            "winner_height",
            "block_hash",
            "winner_base_wei_per_gas",
            "winner_q_wei",
            "winner_cap_wei",
            "receipt_price_wei_per_gas",
            "receipt_tip_wei_per_gas",
            "receipt_gas_used",
            "receipt_gas_cost_wei",
            "receipt_gas_tip_wei",
            "receipt_status",
        ]
    ].to_csv(dest / "receipt_controls.csv", index=False)
    strong = eligible[eligible.winner_basis.isin(["receipt", "roster"])].sort_values(
        ["day", "parent_height", "group"]
    )
    strong[
        [
            "group",
            "day",
            "origin_height",
            "parent_height",
            "cutoff_ms",
            "prev_hash",
            "tx_hash",
            "prev_q_wei",
            "q_wei",
            "winner_hash",
            "winner_height",
            "winner_basis",
            "wait_ms_from_bump",
            "outcome1_strict",
            "outcome5_strict",
        ]
    ].to_csv(dest / "canonical_rises.csv", index=False)
    print(
        f"{len(v)} versions, {len(ep)} nonces, {len(a)} transitions, {len(risk)} risk rows",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    run(p.parse_args().pilot)
