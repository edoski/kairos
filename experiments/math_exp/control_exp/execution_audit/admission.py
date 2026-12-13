"""Price check only. No signing, client calls or estimates of acceptance from a public feed."""

import json
from numbers import Integral

import numpy as np
import pandas as pd

from ..version_validation.manifest import DATA
from ..version_validation.reference import ARMS, array
from ..version_validation.support import EXACT, NEAR, covariates
from .economics import MATCH, ORIGINS
from .factual import BLOCKS, SELECTION

ROOT = DATA / "version_validation"
ACTIONS = ROOT / "support/actions.parquet"
RAISES = ROOT / "histories/raises.parquet"
DYNAMIC = ("prev_q_wei", "q_wei", "prev_cap_wei", "fee_cap")
RESULT = ("tip_check", "fee_check", "both")
PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"
GETH = {
    "client": "ethereum/go-ethereum v1.15.11",
    "pool": "legacypool",
    "txpool.pricebump": 10,
    "txpool.pricelimit": 1,
    "test": "list.Add price predicate only, if predecessor resident",
    "source_blobs": {
        "core/txpool/legacypool/list.go": "736c28ec4a87e819baa975986ff7a34571991132",
        "core/txpool/legacypool/legacypool.go": "0223b456e65969e6bfe94902830dd2733db0760c",
        "eth/api_backend.go": "57f5a5083744c18b6107e9edacaf8c11dde75707",
    },
}


def minimum(old):
    if not isinstance(old, Integral) or old < 0:
        raise ValueError("Nonnegative integer wei required")
    old = int(old)
    return max(old + 1, old * (100 + GETH["txpool.pricebump"]) // 100)


def check(old_tip, tip, old_fee, fee, *, resident):
    """Same sender/nonce, different hashes. Missing caps or unknown predecessor stay unknown."""
    if resident is not True:
        return (UNKNOWN,) * 3

    def leg(before, after):
        if pd.isna(before) or pd.isna(after):
            return UNKNOWN
        if not isinstance(after, Integral) or after < 0:
            raise ValueError("Nonnegative integer wei required")
        return PASS if after >= minimum(before) else FAIL

    tip_result, fee_result = leg(old_tip, tip), leg(old_fee, fee)
    statuses = (tip_result, fee_result)
    combined = UNKNOWN if UNKNOWN in statuses else FAIL if FAIL in statuses else PASS
    return *statuses, combined


def observed(out, targets):
    """Previous signed sighting is a conditional comparison, never a claim of residency."""
    f = pd.read_parquet(RAISES, filters=[("same_transfer", "==", True), ("ambiguous", "==", False)])
    f["prev_seen_ms"] = f.prev_seen_ms.astype("int64")
    blocks = pd.read_parquet(BLOCKS, columns=["parent_height", "base_wei", "x"]).set_index(
        "parent_height"
    )
    covariates(f, blocks, json.loads(SELECTION.read_text())["train_median"])
    assert f.chain_id.eq(1).all() and f.prev_seen_ms.lt(f.new_seen_ms).all()
    assert f.tx_type.eq(2).all() and f.prev_tx_type.eq(2).all()
    assert f.prev_hash.ne(f.tx_hash).all() and f.tx_hash.is_unique
    assert f[list(DYNAMIC)].notna().all().all()
    assert f.q_wei.gt(f.prev_q_wei).all()
    f["min_tip"] = f.prev_q_wei.map(minimum)
    f["min_fee"] = f.prev_cap_wei.map(minimum)
    f[list(RESULT)] = [check(*r, resident=True) for r in f[list(DYNAMIC)].itertuples(index=False)]
    groups = {}
    for name in ("factual_raises", "previous_35", "other_wide"):
        ids = pd.read_csv(out / f"{name}.csv", usecols=["group", "prev_hash", "tx_hash"])
        keys = ["group", "prev_hash", "tx_hash"]
        selected = f.merge(ids, on=keys, validate="one_to_one")
        assert len(selected) == len(ids)
        f[name] = f.tx_hash.isin(ids.tx_hash)
        groups[name] = f[name]
    assert f[list(groups)].sum(axis=1).le(1).all()
    # Price-only overlap diagnoses why a larger public archive need not improve support.
    for level, cols in [("exact", EXACT[-2:]), ("near", NEAR[-4:])]:
        quotes = targets[cols + ["policy", "slot"]].drop_duplicates()
        quotes["path"] = quotes.policy + "/" + quotes.slot.astype(str)
        # Different slots may share the same price bands. Keep a single record per observed pair.
        quotes = quotes.groupby(cols, as_index=False).path.agg("|".join)
        f[level + "_price_only"] = (
            f[cols].merge(quotes, on=cols, how="left", validate="many_to_one").path.array
        )
    f["node_result"] = f["builder_via_node"] = UNKNOWN
    # A canonical inclusion proves availability to that builder, never the path it took.
    f["new_available_child"] = np.where(
        ~f.eligible, "outside_risk_set", np.where(f.outcome1_strict.eq("new"), "proven", UNKNOWN)
    )
    keep = [
        "source_day",
        "chain_id",
        "from",
        "nonce",
        "prev_hash",
        "tx_hash",
        "prev_seen_ms",
        "new_seen_ms",
        *DYNAMIC,
        "min_tip",
        "min_fee",
        *RESULT,
        "node_result",
        "builder_via_node",
        "new_available_child",
        "origin_height",
        "parent_height",
        "slot",
        "expensive",
        "full",
        "age_band",
        "exact_price_only",
        "near_price_only",
        "ineligibility",
        "common_origin",
        "wide_cap",
        "winner_basis",
        "winner_hash",
        "winner_height",
        *groups,
    ]
    f[keep].rename(columns={"from": "sender"}).to_csv(out / "observed_caps.csv", index=False)
    groups.update(
        all_same_transfer=f.same_transfer,
        pending_common=f.eligible & f.common_origin,
        pending_common_wide=f.eligible & f.common_origin & f.wide_cap,
    )
    rows = []
    for group, mask in groups.items():
        g = f[mask]
        rows.append(
            dict(
                sample=group,
                pairs=len(g),
                distinct_nonce=g.group.nunique(),
                **{s: g.both.eq(s).sum() for s in (PASS, FAIL, UNKNOWN)},
                failed_tip=g.tip_check.eq(FAIL).sum(),
                failed_fee=g.fee_check.eq(FAIL).sum(),
                exact_both=(g.min_tip.eq(g.q_wei) & g.min_fee.eq(g.fee_cap)).sum(),
                exact_price_only=g.exact_price_only.notna().sum(),
                near_price_only=g.near_price_only.notna().sum(),
                node_unknown=len(g),
                builder_via_node_unknown=len(g),
                new_available_child_proven=g.new_available_child.eq("proven").sum(),
            )
        )
    summary = pd.DataFrame(rows).set_index("sample")
    summary.to_csv(out / "observed_summary.csv")
    return summary.to_dict("index")


def paths(actions, plans):
    """Reconstruct the archived conditional raise set, including survival weights."""
    expected = []
    bids = array(plans, "q")
    reach = 1 - np.cumsum(array(plans, "inc"), axis=1)
    for j in range(1, 5):
        used = (bids[:, j - 1] >= 0) & (bids[:, j] > bids[:, j - 1])
        part = plans.loc[used, ["origin", "policy", "price_band"]].copy()
        part["slot"] = j + 1
        part["prev_q_wei"], part["q_wei"] = bids[used, j - 1], bids[used, j]
        part["mass"] = reach[used, j - 1]
        expected.append(part)
    keys = ["origin", "policy", "slot", "prev_q_wei", "q_wei"]
    expected = pd.concat(expected)
    raises = actions[actions.action.eq("raise")]
    linked = raises.merge(expected, on=keys, validate="one_to_one")
    assert len(linked) == len(expected) == len(raises)
    np.testing.assert_allclose(linked.mass, linked.reached, atol=1e-14, rtol=0)
    assert linked.wide_cap.all() and linked.active_slot.eq(linked.slot).all()
    assert not linked[["near_n", "exact_n", "near_supported", "exact_supported"]].any().any()
    return linked


def planned(out, linked):
    # wide_cap is a modeling assumption. It supplies neither of the signed fee caps.
    assert not set(("fee_cap", "prev_cap_wei", "maxFeePerGas")) & set(linked)
    keys = ["policy", "slot", "prev_q_wei", "q_wei"]
    menu = linked[keys].drop_duplicates().sort_values(keys)
    menu["min_tip"] = menu.prev_q_wei.map(minimum)
    menu["prev_cap_wei"] = menu["fee_cap"] = pd.NA
    menu[list(RESULT)] = [
        check(*r, resident=True) for r in menu[list(DYNAMIC)].itertuples(index=False)
    ]
    menu.to_csv(out / "menu.csv", index=False)
    g = linked.merge(menu, on=keys, validate="many_to_one")
    g["component"] = g.policy
    match = next(
        r
        for r in json.loads(MATCH.read_text())
        if r["candidate"] == "base" and r["comparator"] == "rise_30_300m"
    )
    weights = {match["left"]: 1 - match["weight"], match["right"]: match["weight"]}
    mix = g[g.policy.isin(weights)].copy()
    mix["reached"] *= mix.policy.map(weights)
    mix["policy"] = "ramp_mix"
    g = pd.concat([g, mix], ignore_index=True)
    total = g.groupby("policy").reached.sum()
    # Disjoint support cells, ordered by marginal coverage for the requested source count.
    cells = ["policy", "component", "slot", *dict.fromkeys(EXACT + NEAR)]
    targets = g[g.policy.isin(["base", "ramp_mix"])].groupby(cells).reached.sum().reset_index()
    targets["share_pp"] = targets.reached / targets.policy.map(total) * 100
    assert not targets.duplicated(NEAR).any() and not targets.duplicated(EXACT).any()
    targets = targets.sort_values(["slot", "policy", "share_pp"], ascending=[True, True, False])
    targets.insert(0, "cell", range(1, len(targets) + 1))
    targets.to_csv(out / "pilot_targets.csv", index=False)

    strata = ["policy", "slot", "price_band", "expensive", "full"]
    for level in ("exact", "near"):
        g["supported_" + level] = g.reached.where(g[level + "_supported"], 0.0)
    grouped = (
        g.groupby([*strata, *RESULT])[["reached", "supported_exact", "supported_near"]]
        .sum()
        .reset_index()
    )
    routes = {
        "geth_tip_only_diagnostic": grouped.tip_check,
        "geth_fee_only_diagnostic": grouped.fee_check,
        "geth_resident_both": grouped.both,
        "geth_predecessor_unseen": UNKNOWN,
        "actual_node": UNKNOWN,
        "builder_in_time": UNKNOWN,
    }
    tables = []
    for route, status in routes.items():
        frame = grouped.assign(route=route, status=status)
        for label in (PASS, FAIL, UNKNOWN):
            frame[label] = frame.reached.where(frame.status.eq(label), 0.0)
        tables.append(frame)
    all_rows = pd.concat(tables)
    sums = ["reached", PASS, FAIL, UNKNOWN, "supported_exact", "supported_near"]
    assert np.allclose(all_rows[[PASS, FAIL, UNKNOWN]].sum(axis=1), all_rows.reached)
    for fields, name in [(strata, "admission_by_slot_regime"), (["policy"], "admission")]:
        result = all_rows.groupby(["route", *fields])[sums].sum()
        if name == "admission":
            index = pd.MultiIndex.from_product(
                [routes, [*ARMS, "ramp_mix"]], names=result.index.names
            )
            result = result.reindex(index, fill_value=0)
        result.to_csv(out / f"{name}.csv")
    return dict(
        raise_rows=len(linked),
        distinct_raises=len(menu),
        pilot_cells=len(targets),
        reference_mass=total.to_dict(),
        first_raise_share_pp=targets[targets.slot.eq(2)].groupby("policy").share_pp.sum().to_dict(),
    )


def run(out):
    plans = pd.read_parquet(
        ORIGINS, filters=[("policy", "in", list(ARMS)), ("evaluator", "==", "history")]
    )
    assert not any("cap" in c.lower() for c in plans)
    actions = pd.read_parquet(ACTIONS)
    linked = paths(actions, plans)
    return dict(policies=planned(out, linked), observed=observed(out, linked), geth=GETH)
