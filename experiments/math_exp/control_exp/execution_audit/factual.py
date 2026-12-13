"""Reconcile July sender/nonce histories and frozen support. No inferred node admissions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..version_validation.history_sources import BASE, DAYS, directory, rpc_inputs
from ..version_validation.support import EXACT, NEAR, covariates

ROOT = BASE / "version_validation"
HISTORY = ROOT / "histories"
SUPPORT = ROOT / "support"
BLOCKS = BASE / "end_to_end/cohort/blocks.parquet"
SELECTION = BASE / "e2e_validation/survival/selection.json"
MATCH = BASE / "full_control/validation/matching.json"
PREVIOUS = ROOT / "verification/previous_35.csv"
CAUSES = ["old", "new", "other", "none", "unknown"]


def inputs() -> list[Path]:
    return [
        BLOCKS,
        SELECTION,
        MATCH,
        PREVIOUS,
        *(
            HISTORY / n
            for n in ("inventory.csv", "raises.parquet", "versions.parquet", "episodes.parquet")
        ),
        *(
            SUPPORT / n
            for n in (
                "inventory.csv",
                "curve.csv",
                "actions.parquet",
                "factual_slots.parquet",
                "first_raise_lag_sensitivity.csv",
            )
        ),
        *(
            p
            for day in DAYS
            for mask in ("phase3_rpc_*.json", "rpc_*.json")
            for p in sorted(directory(day).glob(mask))
        ),
    ]


def _ledger(blocks, pairs):
    inventory = pd.read_csv(HISTORY / "inventory.csv")
    assert tuple(inventory.day) == DAYS and inventory.raw_rows.sum() == 22_941_840
    v = pd.read_parquet(HISTORY / "versions.parquet").set_index("tx_hash", verify_integrity=True)
    ep = pd.read_parquet(HISTORY / "episodes.parquet").set_index("group", verify_integrity=True)
    assert v.chain_id.eq(1).all() and (v.group == v["from"] + ":" + v.nonce.astype(str)).all()
    assert v.groupby("group").size().eq(ep.versions).all()
    rosters, receipts, _, _ = rpc_inputs(DAYS, blocks)
    assert len(rosters) == inventory.rosters.sum()
    hashes = set(v.index)
    mined = {tx: h for h, roster in rosters.items() for tx in roster & hashes}
    assert set(mined) == set(v.index[v.roster_verified_hash])
    assert set(mined) == set(v.index[v.winner_basis.isin(["roster", "receipt"])])
    assert v.loc[list(mined), "confirmed_height"].tolist() == list(mined.values())
    feed = v[v.winner_basis.eq("feed_header") & v.tx_type.eq(2)]
    assert feed.included_at_block_height.eq(feed.confirmed_height).all()
    assert feed.included_block_timestamp_ms.eq(
        feed.confirmed_height.map(blocks.timestamp) * 1000
    ).all()
    winners = v[v.confirmed_height.gt(0)]
    assert winners.group.is_unique and len(winners) == ep.winner_hash.notna().sum()
    assert ep.loc[winners.group, "winner_hash"].tolist() == list(winners.index)
    assert ep.loc[winners.group, "winner_basis"].tolist() == winners.winner_basis.tolist()
    assert ep.loc[winners.group, "winner_height"].tolist() == winners.confirmed_height.tolist()
    type2 = winners[winners.tx_type.eq(2)]
    for src, dst in [("q_wei", "winner_q_wei"), ("fee_cap", "winner_cap_wei")]:
        np.testing.assert_array_equal(type2[src], ep.loc[type2.group, dst])
    np.testing.assert_array_equal(
        type2.confirmed_height.map(blocks.base_wei), ep.loc[type2.group, "winner_base_wei_per_gas"]
    )
    multi = ep[ep.versions.gt(1)]
    assert multi.winner_basis.value_counts().to_dict() == {
        "roster": 2400,
        "feed_header": 109316,
        "unknown": 22265,
    }
    paid = ep[ep.receipt_gas_cost_wei.notna()]
    assert len(paid) == len(receipts) == 6 and paid.versions.eq(1).all()
    for r in paid.itertuples():
        receipt = receipts[r.winner_hash]
        assert receipt["group"] == r.Index
        assert (
            r.receipt_gas_cost_wei
            == receipt["receipt_gas_used"] * receipt["receipt_price_wei_per_gas"]
        )
    assert (pairs.group == pairs["from"] + ":" + pairs.nonce.astype(str)).all()
    for key, tip, cap, seen in [
        ("prev_hash", "prev_q_wei", "prev_cap_wei", "prev_seen_ms"),
        ("tx_hash", "q_wei", "fee_cap", "new_seen_ms"),
    ]:
        signed = v.loc[pairs[key]]
        assert signed.tx_type.eq(2).all()
        for src, dst in [
            ("group", "group"),
            ("q_wei", tip),
            ("fee_cap", cap),
            ("observed_ms", seen),
        ]:
            np.testing.assert_array_equal(signed[src], pairs[dst])
    assert pairs.prev_seen_ms.lt(pairs.new_seen_ms).all()
    for field in ("winner_hash", "winner_height", "winner_basis"):
        pd.testing.assert_series_equal(
            pairs[field].reset_index(drop=True), ep.loc[pairs.group, field].reset_index(drop=True)
        )
    return ep[
        [
            "winner_base_wei_per_gas",
            "winner_q_wei",
            "winner_cap_wei",
            "signed_effective_tip_wei_per_gas",
            "signed_price_wei_per_gas",
        ]
    ]


def _support():
    slots = pd.read_parquet(SUPPORT / "factual_slots.parquet")
    fit = slots[slots.day.le(DAYS[-3])]
    assert not set(fit.group).intersection(slots[slots.day.gt(DAYS[-3])].group)
    inv = pd.read_csv(SUPPORT / "inventory.csv")
    assert tuple(inv.through) == DAYS[:-2]
    for row in inv.itertuples():
        t = fit[fit.day.le(row.through)]
        bumps = t[t.action.eq("raise")]
        known = bumps[bumps.outcome.ne("unknown") & bumps.proof_until_day.le(row.through)]
        assert (len(t), t.group.nunique(), len(bumps), bumps.group.nunique(), len(known)) == (
            row.rows,
            row.episodes,
            row.raises,
            row.raise_episodes,
            row.resolved_raises,
        )
    assert (row.episodes, row.raises, row.raise_episodes, row.resolved_raises) == (29201, 19, 18, 1)
    curve = pd.read_csv(SUPPORT / "curve.csv")
    curve = curve[curve.dimension.eq("action") & curve.stratum.isin(["raise", "post_hold"])]
    actions = pd.read_parquet(
        SUPPORT / "actions.parquet", filters=[("action", "in", ["raise", "post_hold"])]
    )
    # Zero matches on the full development set also rules out matches on every prefix.
    for definition, keys in [("exact", EXACT), ("near", NEAR)]:
        assert actions[keys].drop_duplicates().merge(fit[keys], on=keys).empty
        assert actions[definition + "_n"].eq(0).all()
    mix = next(
        x
        for x in json.loads(MATCH.read_text())
        if x["candidate"] == "base" and x["comparator"] == "rise_30_300m"
    )
    mass = actions.groupby(["policy", "action"]).reached.sum()
    w = mix["weight"]
    mass.loc[("ramp_mix", "raise")] = (1 - w) * mass[mix["left"], "raise"] + w * mass[
        mix["right"], "raise"
    ]
    idx = pd.MultiIndex.from_product([DAYS[:-2], ["exact", "near"]])
    for key, amount in mass.items():
        subset = curve[curve.policy.eq(key[0]) & curve.stratum.eq(key[1])]
        assert subset.set_index(["through", "definition"]).sort_index().index.equals(idx)
        np.testing.assert_allclose(subset.reached, amount, atol=1e-9, rtol=0)
        assert subset[["observed_mass", "covered_mass"]].eq(0).all().all()
    lag = pd.read_csv(SUPPORT / "first_raise_lag_sensitivity.csv")
    assert lag[["main_n", "relaxed_n"]].eq(0).all().all()
    return bumps, mass


def cause(row, start, end, *, canonical):
    """Classify a nonce on (start, end]. A height alone never reveals the winning hash."""
    if row.winner_basis not in (
        ("roster", "receipt") if canonical else ("roster", "receipt", "feed_header")
    ):
        return "unknown"
    if pd.isna(row.winner_hash) or row.winner_height <= start:
        return "unknown"
    if row.winner_height > end:
        return "none"
    return {row.prev_hash: "old", row.tx_hash: "new"}.get(row.winner_hash, "other")


def run(out: Path) -> dict:
    blocks = pd.read_parquet(BLOCKS, filters=[("day", "in", list(DAYS))]).set_index("parent_height")
    assert tuple(blocks.day.unique()) == DAYS
    pairs = pd.read_parquet(
        HISTORY / "raises.parquet",
        filters=[("same_transfer", "==", True), ("ambiguous", "==", False)],
    )
    ledger = _ledger(blocks, pairs)
    bumps, mass = _support()
    old = pd.read_csv(PREVIOUS).set_index("raised_hash", verify_integrity=True)
    eligible = pairs.eligible & pairs.common_origin
    assert len(pairs) == 1269 and eligible.sum() == 38
    rows = pairs[eligible | pairs.tx_hash.isin(old.index)].copy()
    rows = rows.sort_values(["parent_height", "group"]).rename(columns={"from": "sender"})
    rows = covariates(rows, blocks, json.loads(SELECTION.read_text())["train_median"])
    rows["prev_seen_ms"] = rows.prev_seen_ms.astype("int64")
    rows = rows.join(ledger, on="group")
    price = np.minimum(rows.winner_q_wei, rows.winner_cap_wei - rows.winner_base_wei_per_gas)
    assert price.eq(rows.signed_effective_tip_wei_per_gas).all()
    assert (price + rows.winner_base_wei_per_gas).eq(rows.signed_price_wei_per_gas).all()
    for strict, suffix in [(True, "_strict"), (False, "")]:
        for step in (1, 5):
            name = f"outcome{step}{suffix}"
            expected = [
                cause(
                    r,
                    r.parent_height,
                    r.parent_height + 1 if step == 1 else r.deadline_height,
                    canonical=strict,
                )
                for r in rows.itertuples()
            ]
            assert rows[name].tolist() == expected
        rows["origin5" + suffix] = [
            cause(r, r.origin_height, r.deadline_height, canonical=strict)
            for r in rows.itertuples()
        ]
    previous = rows[rows.tx_hash.isin(old.index)]
    assert len(previous) == previous.group.nunique() == len(old) == 35
    assert previous.prev_hash.tolist() == old.loc[previous.tx_hash, "first_hash"].tolist()
    assert (
        previous.origin5.tolist()
        == old.loc[previous.tx_hash, "outcome"].replace("later", "none").tolist()
    )
    assert previous.winner_basis.eq("feed_header").all()
    assert previous.winner_height.le(previous.parent_height).sum() == 33
    wide = rows[rows.eligible & rows.wide_cap].copy()
    before = (wide.parent_height - 1).map(blocks.cutoff_ms)
    valid = (
        wide.prev_seen_ms.le(before)
        & wide.new_seen_ms.gt(before)
        & wide.new_versions_since_previous_cutoff.eq(1)
    )
    strict_rows = wide[valid]
    excluded = wide[~valid].copy()
    excluded["lag_only"] = (
        excluded.slot.eq(2)
        & excluded.visible_versions.eq(2)
        & excluded.first_lag_ms.between(1, 1000)
    )
    assert len(excluded) == 4 and excluded.lag_only.sum() == 1
    assert strict_rows.slot.min() == 3
    strict_rows = strict_rows.assign(active_slot=strict_rows.slot)
    keys = ["group", "parent_height", *dict.fromkeys(EXACT + NEAR)]
    check = strict_rows.merge(bumps, on=keys, validate="one_to_one")
    assert len(check) == len(strict_rows) == 19
    assert (
        check.outcome1_strict.eq(check.outcome).all() and check.outcome1.eq(check.weak_label).all()
    )
    fields = (
        "group chain_id sender nonce day origin_height parent_height cutoff_ms slot expensive "
        "full age_band age_ms visible_versions wide_cap eligible prev_hash tx_hash prev_seen_ms "
        "new_seen_ms prev_q_wei q_wei prev_cap_wei fee_cap winner_basis winner_hash winner_height "
        "winner_base_wei_per_gas winner_q_wei winner_cap_wei signed_effective_tip_wei_per_gas "
        "signed_price_wei_per_gas outcome1_strict outcome5_strict outcome1 outcome5 "
        "origin5_strict origin5"
    ).split()
    strict_rows[fields].to_csv(out / "factual_raises.csv", index=False)
    excluded[fields + ["lag_only"]].to_csv(out / "other_wide.csv", index=False)
    previous[fields].to_csv(out / "previous_35.csv", index=False)
    summary = []
    for cohort, data, horizons in [
        ("actions", strict_rows, ["outcome1", "outcome5"]),
        ("first_per_nonce", strict_rows.drop_duplicates("group"), ["outcome1", "outcome5"]),
        ("previous_35", previous, ["origin5"]),
    ]:
        for horizon in horizons:
            for basis, suffix in [("canonical", "_strict"), ("feed_allowed", "")]:
                counts = data[horizon + suffix].value_counts().reindex(CAUSES, fill_value=0)
                assert counts.sum() == len(data)
                summary.append(
                    dict(
                        cohort=cohort,
                        horizon=horizon,
                        evidence=basis,
                        n=len(data),
                        **counts.to_dict(),
                    )
                )
    pd.DataFrame(summary).to_csv(out / "factual_outcomes.csv", index=False)
    return dict(
        prefixes=14,
        fit_nonces=29201,
        raises=len(strict_rows),
        raise_nonces=strict_rows.group.nunique(),
        senders=strict_rows.sender.nunique(),
        verified_next=int(strict_rows.outcome1_strict.ne("unknown").sum()),
        uncovered_mass={f"{k}/{a}": v for (k, a), v in mass.items()},
    )
