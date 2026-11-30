"""Confronta le etichette di fase 3 con i blocchi del campione prefissato."""

import argparse
import gzip
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from experiments.math_exp.control_exp import mempool_audit as audit
from experiments.math_exp.control_exp.mempool_datasets import cached_rosters, load_market_blocks

ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "outputs/control_exp/mempool_pilot" / audit.DAY
PUBLIC_RPC = "https://rpc.flashbots.net"


def block_roster(block, corpus):
    """Accetta una lista RPC soltanto se è completa e coerente col Corpus."""
    for field, column in (
        ("number", "block_number"),
        ("timestamp", "timestamp"),
        ("baseFeePerGas", "base_fee_per_gas"),
        ("gasUsed", "gas_used"),
        ("gasLimit", "gas_limit"),
    ):
        if audit.exact_int(block[field]) != corpus[column]:
            raise ValueError(f"Discordanza {field} per il blocco {corpus['block_number']}")
    if not audit.HASH_RE.fullmatch(block["hash"]):
        raise ValueError("Hash del blocco non valido")
    hashes = block["transactions"]
    if (
        not isinstance(hashes, list)
        or not all(isinstance(h, str) and audit.HASH_RE.fullmatch(h) for h in hashes)
        or len(hashes) != corpus["tx_count"]
        or len({h.lower() for h in hashes}) != len(hashes)
    ):
        raise ValueError(f"Lista hash incompleta o non valida per {corpus['block_number']}")
    return {h.lower() for h in hashes}


def rpc_request(url, method, params):
    body = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, sort_keys=True
    ).encode()
    # La cache di fase 3 distingue gli endpoint e non salva l'URL o eventuali credenziali.
    key = hashlib.sha256(url.encode() + b"\0" + body).hexdigest()
    return f"phase3_rpc_{key}.json", body


def rpc(store, url, method, params, max_bytes, *, cache_only):
    name, body = rpc_request(url, method, params)
    if cache_only and name not in store.state["files"]:
        return None
    path = store.fetch(url, name, max_bytes, payload=body)
    reply = json.loads(path.read_text())
    if reply.get("jsonrpc") != "2.0" or reply.get("id") != 1 or reply.get("error"):
        raise ValueError(f"Risposta JSON-RPC non valida per {method} {params}")
    if reply.get("result") is None:
        raise ValueError(f"Risultato JSON-RPC mancante per {method} {params}")
    return reply["result"]


def prefetch_blocks(store, url, heights, limit):
    """Riserva il budget prima di inviare gruppi di otto richieste indipendenti."""
    if urlsplit(url).scheme != "https":
        raise ValueError("Atteso un endpoint HTTPS")
    requests = [rpc_request(url, "eth_getBlockByNumber", [hex(h), False]) for h in heights]

    def read(body):
        request = Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "Accept-Encoding": "identity"},
        )
        with urlopen(request, timeout=25) as response:
            declared = response.headers.get("Content-Length")
            if declared is not None and not 0 <= int(declared) <= limit:
                raise ValueError("Content-Length oltre il limite")
            data = response.read(limit)
            if (declared is None and len(data) >= limit) or (
                declared is not None and len(data) != int(declared)
            ):
                raise ValueError("Corpo troncato o oltre il limite")
            return data

    with store._network_lock(), ThreadPoolExecutor(max_workers=8) as pool:
        todo = [(name, body) for name, body in requests if name not in store.state["files"]]
        if store.state["charged_bytes"] + len(todo) * limit > store.download_limit:
            raise ValueError("Budget insufficiente per completare il campione")
        for start in range(0, len(todo), 8):
            batch = todo[start : start + 8]
            store.check_space(len(batch) * limit + 65_536)
            events = [
                {
                    "name": name,
                    "source": urlsplit(url).hostname,
                    "status": "started",
                    "started_at": audit.utc_now(),
                }
                for name, _ in batch
            ]
            store.state["charged_bytes"] += len(batch) * limit
            store.state["requests"].extend(events)
            store._save()
            jobs = [pool.submit(read, body) for _, body in batch]
            failed = None
            for job, event in zip(jobs, events, strict=True):
                try:
                    data = job.result()
                    path = store.write(event["name"], data)
                    event.update(status="complete", bytes=len(data), sha256=audit.sha256(path))
                    store.state["charged_bytes"] -= limit - len(data)
                    store.state["files"][event["name"]] = event
                except (OSError, ValueError) as exc:
                    # Se una lettura fallisce, resta addebitata l'intera prenotazione.
                    event.update(status="failed", error_type=type(exc).__name__)
                    failed = exc
                event["finished_at"] = audit.utc_now()
                store._save()
            if failed is not None:
                return failed
    return None


def read_source_inclusions(archive, blocks, targets):
    source = {h: set() for h in targets}
    heights = {str(h): h for h in targets}
    for chunk in audit.csv_chunks(archive):
        selected = chunk[chunk["included_at_block_height"].isin(heights)]
        columns = ["hash", "included_at_block_height", "included_block_timestamp_ms"]
        for tx_hash, height, timestamp in selected[columns].itertuples(index=False, name=None):
            h = heights[height]
            if audit.exact_int(timestamp) != 1000 * blocks[h]["timestamp"]:
                raise ValueError(f"Timestamp Flashbots incoerente per {h}")
            tx_hash = tx_hash.lower()
            if not audit.HASH_RE.fullmatch(tx_hash) or tx_hash in source[h]:
                raise ValueError(f"Hash Flashbots invalido o duplicato per {h}")
            source[h].add(tx_hash)
    return source


def verify_candidates(path, targets, source, rosters, market):
    per_block = {h: Counter() for h in targets}
    conflicts = {h: len(source[h] - rosters[h]) for h in rosters}
    labels = []
    seen = set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            h = row["outcome_target_height"]
            if h not in per_block:
                continue
            tx_hash = row["tx_hash"]
            if (
                row["parent_height"] != h - 1
                or row["observed_ms"] > market[h]["cutoff_ms"]
                or row["tx_type"] != 2
                or row["outcome_included_next"] not in (None, 0, 1)
                or (h, tx_hash) in seen
            ):
                raise ValueError(f"Riga del pilota incoerente per il blocco {h}")
            seen.add((h, tx_hash))
            counts = per_block[h]
            counts["candidates"] += 1
            old = row["outcome_included_next"]
            counts[f"prior_{old}"] += 1
            if h not in rosters:
                continue
            included = int(tx_hash in rosters[h])
            counts[f"verified_{included}"] += 1
            counts["resolved_unknown"] += old is None
            counts["previous_label_conflicts"] += old is not None and old != included
            counts["included_with_inadmissible_fee"] += included and not row["fee_admissible"]
            if row["fee_admissible"]:
                counts[f"fee_admissible_{included}"] += 1
                counts[f"gas_21000_{included}"] += row["gas"] == 21000
            labels.append(
                {
                    "parent_height": h - 1,
                    "tx_hash": tx_hash,
                    "outcome_target_height": h,
                    "outcome_included_next": included,
                }
            )
    for h, counts in per_block.items():
        if counts["candidates"] != market[h]["type2_hashes"]:
            raise ValueError(f"Numero di candidati discordante per {h}")
    return per_block, conflicts, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Estende a 132 dopo il controllo dei 12"
    )
    parser.add_argument("--cache-only", action="store_true", help="Verifica i dati già locali")
    args = parser.parse_args()

    store = audit.PilotStore(PILOT)
    manifest_path = PILOT / "phase3_label_sample.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_hash = audit.sha256(manifest_path)
    small = manifest["small_sample_target_heights"]
    full = manifest["all_target_heights"]
    if (
        manifest["day_utc"] != store.state["day"]
        or len(small) != 12
        or len(full) != 132
        or sorted(set(full)) != full
        or sorted(set(small)) != small
        or not set(small) <= set(full)
    ):
        raise ValueError("Campione predefinito incoerente")
    if args.full and not args.cache_only:
        previous = json.loads((PILOT / "phase3_labels_small.json").read_text())
        if not previous["passed"] or previous["manifest_sha256"] != manifest_hash:
            raise ValueError("Prima completare il controllo sui 12 blocchi dello stesso manifesto")
    targets = full if args.full else small
    start_ms = int(datetime.fromisoformat(audit.DAY).replace(tzinfo=UTC).timestamp()) * 1000
    end_ms = start_ms + 86_400_000
    datasets_dir = Path(
        os.environ.get("KAIROS_DATASETS_DIR", ROOT / "outputs/zenodo-22094893/datasets")
    )
    blocks, provenance = load_market_blocks(
        datasets_dir / manifest["blocks"]["dataset_id"], start_ms, end_ms
    )
    pilot_report = json.loads((PILOT / "phase3_pilot/report.json").read_text())
    if provenance != manifest["blocks"] or provenance != pilot_report["blocks"]:
        raise ValueError("Corpus diverso dal pilota o dal manifesto")
    archive = PILOT / f"{audit.DAY}.csv.zip"
    if audit.sha256(archive) != pilot_report["zip_sha256"]:
        raise ValueError("Checksum dell'archivio Flashbots diverso dal pilota")
    with gzip.open(PILOT / "phase3_pilot/market.jsonl.gz", "rt", encoding="utf-8") as stream:
        market = {
            row["parent_height"] + 1: row
            for row in map(json.loads, stream)
            if row["parent_height"] + 1 in full
        }
    if (
        market.keys() != set(full)
        or len({row["cutoff_ms"] // 600_000 for row in market.values()}) != len(full)
        or not all(row["warmup_complete"] and h in blocks for h, row in market.items())
    ):
        raise ValueError("Origini o finestre del campione incoerenti")

    charged_before = store.state["charged_bytes"]
    limit = manifest["max_bytes_per_block_response"]
    if limit != 256 * 1024:
        raise ValueError("Il limite per risposta del manifesto deve essere 256 KiB")
    url = os.environ.get("KAIROS_RPC_URL", PUBLIC_RPC)
    cached, _, cached_evidence = cached_rosters(store, blocks)
    rosters, evidence = {}, {}
    for h in targets:
        if blocks[h]["tx_count"] == 0:
            rosters[h], evidence[h] = set(), {"method": "corpus_empty"}
        elif h in cached:
            rosters[h] = cached[h]
            evidence[h] = {"method": "cached_audit_rpc"} | next(
                item for item in cached_evidence if item["height"] == h
            )

    missing_rpc = [h for h in targets if h not in rosters]
    error = None
    if missing_rpc:
        try:
            chain = rpc(store, url, "eth_chainId", [], 4096, cache_only=args.cache_only)
            if chain is not None and audit.exact_int(chain) != 1:
                raise ValueError("L'endpoint RPC non riporta Ethereum mainnet")
            if chain is not None:
                prefetch_error = None
                if args.full and not args.cache_only:
                    prefetch_error = prefetch_blocks(store, url, missing_rpc, limit)
                for h in missing_rpc:
                    block = rpc(
                        store,
                        url,
                        "eth_getBlockByNumber",
                        [hex(h), False],
                        limit,
                        cache_only=args.cache_only or args.full,
                    )
                    if block is not None:
                        rosters[h] = block_roster(block, blocks[h])
                        evidence[h] = {"method": "rpc", "block_hash": block["hash"]}
                if prefetch_error is not None:
                    raise prefetch_error
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # Conserva i riscontri già ottenuti senza fare retry o cambiare campione.
            error = {
                "type": type(exc).__name__,
                "reason_type": type(getattr(exc, "reason", None)).__name__,
                "http_status": getattr(exc, "code", None),
                "height": next((h for h in missing_rpc if h not in rosters), None),
            }
    source = read_source_inclusions(archive, blocks, targets)
    per_block, conflicts, labels = verify_candidates(
        PILOT / "phase3_pilot/inclusion.jsonl.gz", targets, source, rosters, market
    )
    counts = Counter()
    for h in targets:
        counts.update(per_block[h])
    report = {
        "manifest_sha256": manifest_hash,
        "blocks": provenance,
        "requested": targets,
        "verified": [h for h in targets if h in rosters],
        "missing": [h for h in targets if h not in rosters],
        "endpoint_host": urlsplit(url).hostname,
        "rpc_error": error,
        "new_http_bytes": store.state["charged_bytes"] - charged_before,
        "charged_http_bytes": store.state["charged_bytes"],
        "counts": dict(counts),
        "per_block": [
            {
                "height": h,
                "cutoff_ms": market[h]["cutoff_ms"],
                "parent_x": market[h]["parent_x"],
                "next_base_fee_wei": market[h]["next_base_fee_wei"],
                "onchain_count": blocks[h]["tx_count"],
                "flashbots_reported": len(source[h]),
                "flashbots_hashes_absent_from_roster": conflicts.get(h),
                "evidence": evidence.get(h),
                **per_block[h],
            }
            for h in targets
        ],
    }
    report["passed"] = (
        not report["missing"]
        and not error
        and not sum(conflicts.values())
        and not counts["previous_label_conflicts"]
        and not counts["included_with_inadmissible_fee"]
    )
    stem = "phase3_labels_full" if args.full else "phase3_labels_small"
    if report["passed"]:
        rows = "".join(json.dumps(row) + "\n" for row in labels).encode()
        store.write(f"{stem}_rows.jsonl.gz", gzip.compress(rows, compresslevel=3, mtime=0))
    else:
        stem += "_partial"
    store.write_json(f"{stem}.json", report)
    print(f"Verificati {len(rosters)}/{len(targets)} blocchi. Rapporto: {stem}.json")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
