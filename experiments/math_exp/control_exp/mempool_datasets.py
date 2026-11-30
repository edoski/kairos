"""Fase 3: feature al cutoff, etichette del blocco successivo e copertura."""

import hashlib
import json

import pandas as pd
from blockweaver import open_dataset

from experiments.math_exp.control_exp import mempool_audit as audit
from experiments.math_exp.control_exp import mempool_replay as replay
from kairos.temporal import _forming_child_base_fee


def load_market_blocks(directory, start_ms, end_ms):
    dataset = open_dataset(directory)
    if dataset.chain_id != 1:
        raise ValueError("Atteso un Corpus Ethereum mainnet")
    frame = pd.read_parquet(
        dataset.data_path,
        filters=[("timestamp", ">=", start_ms // 1000), ("timestamp", "<", end_ms // 1000)],
    ).sort_values("block_number")
    blocks = {
        int(row["block_number"]): {key: int(value) for key, value in row.items()}
        for row in frame.to_dict("records")
    }
    replay.validate_blocks({h: row["timestamp"] * 1000 for h, row in blocks.items()})
    if len(blocks) != len(frame):
        raise ValueError("Altezze duplicate")
    for row in blocks.values():
        if (
            row["gas_limit"] < 2
            or not 0 <= row["gas_used"] <= row["gas_limit"]
            or row["base_fee_per_gas"] < 0
            or row["tx_count"] < 0
            or (row["tx_count"] == 0) != (row["gas_used"] == 0)
            or not 0
            <= row["effective_priority_fee_per_gas_p50"]
            <= row["effective_priority_fee_per_gas_p90"]
        ):
            raise ValueError(f"Aggregati incoerenti nel blocco {row['block_number']}")
    return blocks, {
        "dataset_id": str(dataset.dataset_id),
        "dataset_sha256": audit.sha256(dataset.data_path),
        "chain_id": dataset.chain_id,
    }


def cached_rosters(store, blocks):
    """Rilegge solo le liste complete già riconciliate nella fase 1."""

    def cached(method, params):
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        name = f"rpc_{digest}.json"
        path = store.directory / name
        if audit.sha256(path) != store.state["files"][name]["sha256"]:
            raise ValueError(f"Checksum cache RPC diverso: {name}")
        reply = json.loads(path.read_text())
        if reply.get("error") or reply.get("result") is None:
            raise ValueError(f"Cache RPC senza risultato: {name}")
        return reply["result"]

    if audit.exact_int(cached("eth_chainId", [])) != 1:
        raise ValueError("Cache di un'altra chain")
    rosters, receipts, evidence = {}, {}, []
    records = json.loads((store.directory / "rpc_reconciliation.json").read_text())
    for record in records:
        if record["status"] != "confirmed" or not all(record["checks"].values()):
            continue
        tx_hash = record["hash"].lower()
        receipt = cached("eth_getTransactionReceipt", [record["hash"]])
        h = audit.exact_int(receipt["blockNumber"])
        if h not in blocks:
            continue
        by_hash = cached("eth_getBlockByHash", [receipt["blockHash"], False])
        block = cached("eth_getBlockByNumber", [hex(h), False])
        if not (
            by_hash == block
            and block["hash"] == receipt["blockHash"]
            and receipt["transactionHash"].lower() == tx_hash
        ):
            raise ValueError(f"Cache canonica o ricevuta incoerente per {h}")
        for rpc_name, column in (
            ("number", "block_number"),
            ("timestamp", "timestamp"),
            ("gasUsed", "gas_used"),
            ("gasLimit", "gas_limit"),
            ("baseFeePerGas", "base_fee_per_gas"),
        ):
            if audit.exact_int(block[rpc_name]) != blocks[h][column]:
                raise ValueError(f"Cache e Corpus non concordano per {h}")
        hashes = {value.lower() for value in block["transactions"]}
        if (
            len(hashes) != len(block["transactions"])
            or len(hashes) != blocks[h]["tx_count"]
            or not all(audit.HASH_RE.fullmatch(value) for value in hashes)
            or tx_hash not in hashes
        ):
            raise ValueError(f"Lista hash non valida o incompleta per {h}")
        status = audit.exact_int(receipt["status"])
        if status not in (0, 1):
            raise ValueError(f"Stato ricevuta non valido per {h}")
        rosters[h] = hashes
        receipts[tx_hash] = status
        evidence.append(
            {"height": h, "block_hash": block["hash"], "checked_at": record["checked_at"]}
        )
    return rosters, receipts, evidence


def quantile(pairs, percentile):
    """Quantile empirico a rango intero di coppie (valore, peso)."""
    pairs = sorted(pairs)
    if not pairs:
        return None
    rank = (sum(weight for _, weight in pairs) * percentile + 99) // 100
    cumulative = 0
    for value, weight in pairs:
        cumulative += weight
        if cumulative >= rank:
            return value
    raise ValueError("Rango non raggiunto")


def snapshot(state, parent, summary):
    """Gli esiti di h+1 sono fuori da questa funzione."""
    base = _forming_child_base_fee(
        parent["base_fee_per_gas"], parent["gas_used"], parent["gas_limit"]
    )
    candidates, tips, gas_by_group, first_gap = [], [], {}, {}
    for tx in sorted(state.pending.values(), key=lambda tx: tx.tx_hash):
        if tx.tx_type != 2:
            continue
        if tx.tip_cap > tx.fee_cap:
            raise ValueError(f"Tipo 2 con tip cap superiore al fee cap: {tx.tx_hash}")
        admissible = tx.fee_cap >= base
        tip = min(tx.tip_cap, tx.fee_cap - base) if admissible else None
        if tip is not None:
            tips.append((tip, tx.gas))
        key = (tx.sender, tx.nonce)
        # Una sola versione per sender e nonce può consumare gas.
        gas_by_group[key] = max(gas_by_group.get(key, 0), tx.gas)
        floor = state.nonce_floor.get(tx.sender)
        nonces = state.groups[tx.sender]
        nonce_status = "no_anchor"
        if floor is not None:
            if tx.sender not in first_gap:
                gap = floor
                while gap in nonces:
                    gap += 1
                first_gap[tx.sender] = gap
            nonce_status = (
                "contiguous_lower_bound"
                if tx.nonce < first_gap[tx.sender]
                else "after_observed_gap"
            )
        candidates.append(
            {
                "parent_height": summary["parent_height"],
                **tx._asdict(),
                "age_ms": summary["cutoff_ms"] - tx.observed_ms,
                "fee_admissible": admissible,
                "effective_tip_wei": tip,
                "same_nonce_hashes": len(nonces[tx.nonce]),
                "nonce_lower_bound": floor,
                "nonce_status": nonce_status,
                "executability_uncertain": True,
                "sampling_weight": 1,
            }
        )
    empty = parent["tx_count"] == 0
    p50 = None if empty else parent["effective_priority_fee_per_gas_p50"]
    p90 = None if empty else parent["effective_priority_fee_per_gas_p90"]
    unweighted_tips = [(tip, 1) for tip, _ in tips]
    market = {
        "parent_height": summary["parent_height"],
        "cutoff_ms": summary["cutoff_ms"],
        "warmup_complete": summary["warmup_complete"],
        "parent_empty": empty,
        "parent_base_fee_wei": parent["base_fee_per_gas"],
        "next_base_fee_wei": base,
        "parent_x": 2 * parent["gas_used"] / parent["gas_limit"],
        "parent_tip_p50_wei": p50,
        "parent_tip_p90_wei": p90,
        "parent_tip_spread_wei": None if empty else p90 - p50,
        "observed_hashes": summary["observed_hashes"],
        "sender_nonce_groups": summary["sender_nonce_groups"],
        "type2_hashes": len(candidates),
        "type2_gas_group_upper_sum": sum(gas_by_group.values()),
        "type2_fee_inadmissible_share": (
            (len(candidates) - len(tips)) / len(candidates) if candidates else None
        ),
        "type2_tip_p50_hash_wei": quantile(unweighted_tips, 50),
        "type2_tip_p90_hash_wei": quantile(unweighted_tips, 90),
        "type2_tip_p50_requested_gas_wei": quantile(tips, 50),
        "type2_age_p50_ms": quantile([(row["age_ms"], 1) for row in candidates], 50),
    }
    return market, candidates


def label(candidate, target, source_hashes, included_nonces, roster, receipts, latency_ms):
    """Un esito nullo indica che l'evidenza disponibile non risolve la riga."""
    tx_hash = candidate["tx_hash"]
    winner = included_nonces.get((candidate["sender"], candidate["nonce"]))
    other_nonce = winner is not None and winner != tx_hash
    if roster is not None:
        y, basis = int(tx_hash in roster), "complete_block"
    elif tx_hash in source_hashes:
        y, basis = 1, "source_inclusion"
    elif other_nonce:
        y, basis = 0, "same_nonce_other_included"
    else:
        y, basis = None, "unresolved"
    if y == 1 and (other_nonce or not candidate["fee_admissible"]):
        raise ValueError(f"Inclusione incoerente per {tx_hash}")
    return {
        "outcome_target_height": target["block_number"],
        "outcome_available_ms": (
            target["timestamp"] * 1000 + latency_ms if y is not None else None
        ),
        "outcome_included_next": y,
        "outcome_basis": basis,
        "outcome_complete_block": roster is not None,
        "outcome_same_nonce_other_included": other_nonce,
        "outcome_receipt_status": receipts.get(tx_hash) if y == 1 else None,
    }


def iter_tables(
    arrivals,
    inclusions,
    blocks,
    origins,
    rosters,
    receipts,
    *,
    start_ms,
    latency_ms,
    ttl_ms,
    warmup_ms,
):
    state = replay.MempoolReplay(
        arrivals(),
        inclusions(),
        latency_ms=latency_ms,
        ttl_ms=ttl_ms,
        start_ms=start_ms,
        warmup_ms=warmup_ms,
    )
    target_events = iter(inclusions())
    event = next(target_events, None)
    previous_arrivals = None
    for h in origins:
        summary = state.advance(h, blocks[h]["timestamp"] * 1000)
        market, candidates = snapshot(state, blocks[h], summary)
        market["arrivals_since_previous_origin"] = (
            None if previous_arrivals is None else summary["arrival_events"] - previous_arrivals
        )
        previous_arrivals = summary["arrival_events"]
        # Il controllo sul target è una verifica. Il valore salvato viene solo dal parent.
        target = blocks[h + 1]
        if target["timestamp"] * 1000 <= market["cutoff_ms"]:
            raise ValueError(f"Cutoff non precedente al target {h + 1}")
        if market["next_base_fee_wei"] != target["base_fee_per_gas"]:
            raise ValueError(f"Base fee ricostruita diversa dal target {h + 1}")
        source_hashes, included_nonces = set(), {}
        while event is not None and event[1][0] <= h + 1:
            height, tx_hash, sender, nonce = event[1]
            if height == h + 1:
                source_hashes.add(tx_hash)
                key = (sender, nonce)
                if key in included_nonces:
                    raise ValueError(
                        f"Due inclusioni dello stesso sender/nonce nel blocco {height}"
                    )
                included_nonces[key] = tx_hash
            event = next(target_events, None)
        roster = set() if target["tx_count"] == 0 else rosters.get(h + 1)
        if len(source_hashes) > target["tx_count"] or (
            roster is not None and not source_hashes <= roster
        ):
            raise ValueError(f"Inclusioni fonte incompatibili con il blocco {h + 1}")
        observations = [
            row | label(row, target, source_hashes, included_nonces, roster, receipts, latency_ms)
            for row in candidates
        ]
        coverage = {
            "target_height": h + 1,
            "onchain_tx_count": target["tx_count"],
            "source_included_hashes": len(source_hashes),
            "source_pending_at_cutoff_in_target": len(source_hashes.intersection(state.pending)),
            "complete_roster": roster is not None,
            "pending_observed_hashes_in_target": (
                len(roster.intersection(state.pending)) if roster is not None else None
            ),
        }
        yield market, observations, coverage
