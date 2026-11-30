"""Audit descrittivo Flashbots: nessuna ricostruzione ex ante o stima di q."""

from __future__ import annotations

import hashlib
import json
import os
import re
import resource
import sqlite3
import sys
import zipfile
from collections import Counter
from contextlib import contextmanager
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

import pandas as pd

DAY = "2026-07-19"
BASE_URL = "https://mempool-dumpster.flashbots.net/ethereum/mainnet/2026-07/"
CSV_COLUMNS = (
    "timestamp_ms",
    "hash",
    "chain_id",
    "from",
    "to",
    "value",
    "nonce",
    "gas",
    "gas_price",
    "gas_tip_cap",
    "gas_fee_cap",
    "data_size",
    "data_4bytes",
    "sources",
    "included_at_block_height",
    "included_block_timestamp_ms",
    "inclusion_delay_ms",
    "tx_type",
)
INTEGER_COLUMNS = (
    "timestamp_ms",
    "chain_id",
    "value",
    "nonce",
    "gas",
    "gas_price",
    "gas_tip_cap",
    "gas_fee_cap",
    "data_size",
    "included_at_block_height",
    "included_block_timestamp_ms",
    "inclusion_delay_ms",
    "tx_type",
)
OUTCOME_COLUMNS = {"included_at_block_height", "included_block_timestamp_ms", "inclusion_delay_ms"}
NULLS = {"", "null", "NULL", "\\N"}
HASH_RE = re.compile(r"0x[0-9a-fA-F]{64}\Z")
ADDRESS_RE = re.compile(r"0x[0-9a-fA-F]{40}\Z")


def utc_now():
    return datetime.now(UTC).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exact_int(value):
    """Niente passaggio attraverso float, neppure per valori oltre uint64."""
    value = str(value).strip()
    if value in NULLS:
        return None
    if re.fullmatch(r"-?\d+", value):
        return int(value, 10)
    if re.fullmatch(r"0[xX][0-9a-fA-F]+", value):
        return int(value, 16)
    raise ValueError(f"Intero non valido: {value[:60]!r}")


class PilotStore:
    """Budget dei corpi HTTP, persistente e conservativo in caso d'interruzione.

    Un solo processo alla volta. Nessun retry o ripresa automatica di download parziali.
    Il limite locale comprende ogni file nella cartella, anche temporanei e audit SQLite.
    """

    def __init__(self, directory, download_limit=157_286_400, local_limit=1_073_741_824):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.download_limit = download_limit
        self.local_limit = local_limit
        if min(download_limit, local_limit) <= 0:
            raise ValueError("I budget devono essere positivi")
        self.state_path = self.directory / "acquisition.json"
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
            if self.state["day"] != DAY:
                raise ValueError("Registro di un altro giorno")
        else:
            if any(self.directory.iterdir()):
                raise ValueError("Cartella non vuota senza registro: budget precedente ignoto")
            self.state = {"day": DAY, "charged_bytes": 0, "files": {}, "requests": []}
            self._save()
        if self.state["charged_bytes"] > download_limit:
            raise ValueError("Budget cumulativo già superato")
        self.check_space()

    def disk_bytes(self):
        paths = list(self.directory.rglob("*"))
        if any(p.is_symlink() for p in paths):
            raise ValueError("Link simbolici non consentiti nella cartella del pilota")
        return sum(p.stat().st_size for p in paths if p.is_file())

    def check_space(self, additional=0):
        if self.disk_bytes() + additional > self.local_limit:
            raise ValueError("Limite locale del pilota insufficiente")

    def write(self, name, data):
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Usare un nome file semplice")
        if isinstance(data, str):
            data = data.encode()
        self.check_space(len(data))
        target = self.directory / name
        temporary = target.with_name(target.name + ".tmp")
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)
        return target

    def write_json(self, name, value):
        return self.write(name, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))

    def _save(self):
        self.state["download_limit"] = self.download_limit
        self.state["local_limit"] = self.local_limit
        self.write_json("acquisition.json", self.state)

    @contextmanager
    def _network_lock(self):
        lock = self.directory / ".network.lock"
        with lock.open("x"):
            try:
                # Rileggere il registro evita che due istanze riusino un budget vecchio.
                self.state = json.loads(self.state_path.read_text())
                yield
            finally:
                lock.unlink()

    def fetch(self, url, name, max_bytes, *, payload=None):
        """Cache verificata; prenota ogni lettura PRIMA di riceverne il corpo."""
        if Path(name).name != name or name in {".", ".."} or urlsplit(url).scheme != "https":
            raise ValueError("Nome o protocollo non ammesso")
        with self._network_lock():
            cached = self.state["files"].get(name)
            target = self.directory / name
            if cached:
                if not target.is_file() or sha256(target) != cached["sha256"]:
                    raise ValueError(f"Cache alterata o mancante: {name}")
                return target
            if target.exists() or target.with_suffix(target.suffix + ".part").exists():
                raise ValueError(f"File non registrato/parziale: {name}; nessun retry automatico")
            event = {"name": name, "started_at": utc_now(), "status": "started"}
            # Gli URL RPC possono contenere credenziali: registrarne solo l'host.
            event["source"] = url if payload is None else urlsplit(url).hostname
            self.state["requests"].append(event)
            self._save()
            headers = {"Accept-Encoding": "identity", "User-Agent": "KAIROS-phase1-audit"}
            if payload is not None:
                headers["Content-Type"] = "application/json"
            request = Request(url, data=payload, headers=headers)
            partial = target.with_suffix(target.suffix + ".part")
            try:
                with urlopen(request, timeout=25) as response:
                    length = response.headers.get("Content-Length")
                    length = int(length) if length is not None else None
                    event["content_length"] = length
                    event["etag"] = response.headers.get("ETag")
                    event["last_modified"] = response.headers.get("Last-Modified")
                    if payload is None and response.geturl() != url:
                        raise ValueError("Redirect inatteso; non scaricato")
                    remaining = self.download_limit - self.state["charged_bytes"]
                    if length is not None and (length < 0 or length > min(max_bytes, remaining)):
                        raise ValueError("Content-Length oltre il budget disponibile")
                    received = 0
                    with partial.open("xb") as stream:
                        while length is None or received < length:
                            available = min(
                                max_bytes - received,
                                self.download_limit - self.state["charged_bytes"],
                            )
                            if available <= 0:
                                raise ValueError("Limite del corpo raggiunto senza EOF verificato")
                            size = min(1024**2, available)
                            if length is not None:
                                size = min(size, length - received)
                            self.check_space(size + 65_536)
                            self.state["charged_bytes"] += size
                            self._save()
                            chunk = response.read(size)
                            stream.write(chunk)
                            stream.flush()
                            received += len(chunk)
                            self.state["charged_bytes"] -= size - len(chunk)
                            self._save()
                            if not chunk:
                                break
                    if length is not None and received != length:
                        raise ValueError("Risposta HTTP troncata")
                partial.replace(target)
                event.update(status="complete", bytes=received, sha256=sha256(target))
                self.state["files"][name] = dict(event)
            except Exception as error:
                event.update(status="failed", error_type=type(error).__name__)
                raise
            finally:
                event["finished_at"] = utc_now()
                if event["status"] == "complete":
                    self.state["files"][name] = dict(event)
                self._save()
            return target

    def head(self, url):
        with self._network_lock():
            with urlopen(Request(url, method="HEAD"), timeout=25) as response:
                result = {
                    "url": url,
                    "checked_at": utc_now(),
                    "status": response.status,
                    "content_length": response.headers.get("Content-Length"),
                    "etag": response.headers.get("ETag"),
                    "last_modified": response.headers.get("Last-Modified"),
                }
            self.state["requests"].append({"method": "HEAD", **result})
            self._save()
            return result


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.extend(v for k, v in attrs if k == "href" and v)


def inspect_source(store):
    index = store.fetch(BASE_URL + "index.html", "index.html", 1024**2)
    parser = _Links()
    parser.feed(index.read_text())
    files = sorted({urljoin(BASE_URL, link) for link in parser.links if DAY in link})
    allowed = {BASE_URL + DAY + suffix for suffix in (".csv.zip", ".parquet", "_summary.txt")}
    if BASE_URL + DAY + ".csv.zip" not in files:
        raise ValueError("CSV ZIP del giorno non elencato nell'indice")
    summary = store.fetch(BASE_URL + DAY + "_summary.txt", "summary.txt", 65_536)
    result = {
        "day": DAY,
        "files": files,
        "summary_text": summary.read_text(),
        "sourcelog_listed": any("sourcelog" in p for p in files),
    }
    result["head"] = []
    for url in files:
        if url in allowed:
            try:
                result["head"].append(store.head(url))
            except OSError as error:
                result["head"].append({"url": url, "error_type": type(error).__name__})
    store.write_json("source_inventory.json", result)
    return result


def csv_chunks(archive, block_rows=50_000, max_rows=None):
    """Lettura dallo ZIP senza estrazione, senza inferenza numerica di pandas."""
    if block_rows <= 0 or (max_rows is not None and max_rows <= 0):
        raise ValueError("Numero di righe non positivo")
    with zipfile.ZipFile(archive) as zipped:
        members = [p for p in zipped.infolist() if not p.is_dir()]
        if len(members) != 1 or not members[0].filename.endswith(".csv"):
            raise ValueError("Atteso un solo CSV nello ZIP")
        if members[0].file_size > 2 * 1024**3:
            raise ValueError("CSV espanso oltre 2 GiB: fermarsi e rivalutare il pilota")
        with zipped.open(members[0]) as stream:
            reader = pd.read_csv(
                stream,
                dtype=str,
                keep_default_na=False,
                na_filter=False,
                chunksize=block_rows,
                nrows=max_rows,
                encoding="utf-8-sig",
            )
            for chunk in reader:
                if tuple(chunk.columns) != CSV_COLUMNS:
                    raise ValueError(
                        f"Schema CSV diverso da quello documentato: {list(chunk.columns)}"
                    )
                yield chunk


def audit_archive(archive, store, *, block_rows=50_000, max_rows=None, per_hour=4):
    """Audit anche dei tipi esclusi; campione pulito limitato a EIP-1559 tipo 2."""
    if per_hour < 1:
        raise ValueError("Il campione per strato deve essere positivo")
    start_ms = int(datetime.fromisoformat(DAY).replace(tzinfo=UTC).timestamp()) * 1000
    end_ms = start_ms + 86_400_000
    counts = Counter(
        dict.fromkeys(
            (
                "wrong_or_missing_chain",
                "duplicate_hash",
                "conflicting_duplicate_hash",
                "timestamp_outside_day_or_missing",
            ),
            0,
        )
    )
    types, sources, sentinels = Counter(), Counter(), Counter()
    fields = {c: Counter() for c in CSV_COLUMNS}
    ranges = {c: [None, None] for c in INTEGER_COLUMNS}
    hourly = [0] * 24
    minutes = [0] * 1440
    selected = {}
    peak_chunk_bytes = 0
    database = store.directory / "audit.partial.sqlite"
    if database.exists():
        raise ValueError("Audit parziale presente: rimuoverlo prima di ripetere la scansione")
    connection = sqlite3.connect(database)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA cache_size=-8192")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute(
            "CREATE TABLE seen (hash TEXT PRIMARY KEY, fingerprint TEXT, sn TEXT, conflict INTEGER)"
        )
        connection.execute("CREATE INDEX seen_sn ON seen(sn)")
        for chunk in csv_chunks(archive, block_rows, max_rows):
            peak_chunk_bytes = max(peak_chunk_bytes, int(chunk.memory_usage(deep=True).sum()))
            free = store.local_limit - store.disk_bytes() - 4 * 1024**2
            current_pages = connection.execute("PRAGMA page_count").fetchone()[0]
            if free < 0:
                raise ValueError("Spazio insufficiente per l'audit")
            connection.execute(f"PRAGMA max_page_count={current_pages + free // 4096}")
            for values in chunk.itertuples(index=False, name=None):
                raw = dict(zip(CSV_COLUMNS, values, strict=True))
                counts["rows"] += 1
                parsed = {}
                invalid = set()
                for key, value in raw.items():
                    missing = value.strip() in NULLS
                    fields[key]["null"] += missing
                    if key in INTEGER_COLUMNS:
                        try:
                            number = exact_int(value)
                            parsed[key] = number
                            if number is not None:
                                fields[key]["zero"] += number == 0
                                fields[key]["negative"] += number < 0
                                lo, hi = ranges[key]
                                ranges[key] = [
                                    number if lo is None else min(lo, number),
                                    number if hi is None else max(hi, number),
                                ]
                                if number < 0 and key != "inclusion_delay_ms":
                                    invalid.add(key)
                        except ValueError:
                            parsed[key] = None
                            invalid.add(key)
                            fields[key]["invalid_integer"] += 1
                valid_hash = bool(HASH_RE.fullmatch(raw["hash"]))
                valid_sender = bool(ADDRESS_RE.fullmatch(raw["from"]))
                valid_to = raw["to"].strip() in NULLS or bool(ADDRESS_RE.fullmatch(raw["to"]))
                counts["invalid_hash"] += not valid_hash
                counts["invalid_sender"] += not valid_sender
                counts["invalid_to"] += not valid_to
                types[str(parsed["tx_type"])] += 1
                sources[raw["sources"]] += 1
                observed = parsed["timestamp_ms"]
                in_day = observed is not None and start_ms <= observed < end_ms
                if in_day:
                    minute = (observed - start_ms) // 60_000
                    minutes[minute] += 1
                    hourly[minute // 60] += 1
                else:
                    counts["timestamp_outside_day_or_missing"] += 1
                height, timestamp = (
                    parsed["included_at_block_height"],
                    parsed["included_block_timestamp_ms"],
                )
                included = (
                    height is not None and height > 0 and timestamp is not None and timestamp > 0
                )
                height_state = "null" if height is None else ("zero" if height == 0 else "nonzero")
                time_state = (
                    "null" if timestamp is None else ("zero" if timestamp == 0 else "nonzero")
                )
                sentinels[f"height={height_state};timestamp={time_state}"] += 1
                counts["inclusion_recorded"] += included
                counts["inclusion_unresolved"] += not included
                counts["inclusion_fields_disagree"] += bool(height and height > 0) != bool(
                    timestamp and timestamp > 0
                )
                counts["included_after_day"] += included and timestamp >= end_ms
                delay = parsed["inclusion_delay_ms"]
                counts["negative_delay_recorded"] += delay is not None and delay < 0
                if included and observed is not None and delay is not None:
                    counts["delay_formula_mismatch"] += delay != timestamp - observed
                if parsed["chain_id"] != 1:
                    counts["wrong_or_missing_chain"] += 1
                if valid_hash:
                    fingerprint = hashlib.sha256(json.dumps(values).encode()).hexdigest()
                    sn = (
                        f"{raw['from'].lower()}:{parsed['nonce']}"
                        if valid_sender and parsed["nonce"] is not None
                        else None
                    )
                    old = connection.execute(
                        "SELECT fingerprint FROM seen WHERE hash=?", (raw["hash"].lower(),)
                    ).fetchone()
                    if old:
                        counts["duplicate_hash"] += 1
                        counts["conflicting_duplicate_hash"] += old[0] != fingerprint
                        if old[0] != fingerprint:
                            connection.execute(
                                "UPDATE seen SET conflict=1 WHERE hash=?", (raw["hash"].lower(),)
                            )
                    else:
                        connection.execute(
                            "INSERT INTO seen VALUES (?, ?, ?, 0)",
                            (raw["hash"].lower(), fingerprint, sn),
                        )
                required = (
                    "timestamp_ms",
                    "chain_id",
                    "tx_type",
                    "nonce",
                    "gas",
                    "gas_tip_cap",
                    "gas_fee_cap",
                )
                clean = (
                    valid_hash
                    and valid_sender
                    and valid_to
                    and in_day
                    and parsed["chain_id"] == 1
                    and parsed["tx_type"] == 2
                    and not invalid
                    and all(parsed[k] is not None for k in required)
                    and parsed["gas"] > 0
                    and parsed["gas_fee_cap"] >= parsed["gas_tip_cap"]
                )
                counts["clean_type2_rows"] += clean
                if clean:
                    labels = [f"hour_{(observed - start_ms) // 3_600_000:02d}"]
                    if not included:
                        labels.append("unresolved")
                    if included and timestamp >= end_ms:
                        labels.append("after_midnight")
                    if delay is not None and delay < 0:
                        labels.append("negative_delay")
                    for label in labels:
                        bucket = selected.setdefault(label, {})
                        bucket[raw["hash"].lower()] = {"raw": raw, "integers": parsed}
                        if len(bucket) > per_hour:
                            del bucket[max(bucket)]
            connection.commit()
            store.check_space()
        counts["unique_valid_hash"] = connection.execute("SELECT COUNT(*) FROM seen").fetchone()[0]
        counts["sender_nonce_multiple_hash_groups"] = connection.execute(
            "SELECT COUNT(*) FROM (SELECT sn FROM seen WHERE sn IS NOT NULL "
            "GROUP BY sn HAVING COUNT(*) > 1)"
        ).fetchone()[0]
        for bucket in selected.values():
            for key in list(bucket):
                if connection.execute("SELECT conflict FROM seen WHERE hash=?", (key,)).fetchone()[
                    0
                ]:
                    del bucket[key]
    finally:
        connection.close()
        database.unlink(missing_ok=True)
    sample_by_hash = {}
    for label, bucket in sorted(selected.items()):
        for key, row in sorted(bucket.items()):
            if key not in sample_by_hash:
                sample_by_hash[key] = {**row, "strata": []}
            sample_by_hash[key]["strata"].append(label)
    empty_run = max_empty = 0
    for value in minutes:
        empty_run = empty_run + 1 if value == 0 else 0
        max_empty = max(max_empty, empty_run)
    return {
        "day": DAY,
        "scope": "full_day" if max_rows is None else "prefix_sample",
        "archive_sha256": sha256(archive),
        "checked_at": utc_now(),
        "counts": dict(counts),
        "types": dict(types),
        "fields": {
            c: {
                **dict(v),
                "min": ranges.get(c, [None, None])[0],
                "max": ranges.get(c, [None, None])[1],
                "availability": "outcome_only"
                if c in OUTCOME_COLUMNS
                else ("aggregate_not_first_source_time" if c == "sources" else "observation"),
            }
            for c, v in fields.items()
        },
        "sources_top20": sources.most_common(20),
        "inclusion_sentinels": dict(sentinels),
        "hourly_utc": hourly,
        "empty_minutes": minutes.count(0),
        "max_consecutive_empty_minutes": max_empty,
        "peak_raw_chunk_bytes": peak_chunk_bytes,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "sample": list(sample_by_hash.values()),
        "sample_rule": (
            f"{per_hour} smallest hashes per UTC hour + unresolved/after-midnight/negative-delay "
            "strata; type2 only; conflicting hashes excluded"
        ),
    }


def reconcile_local(sample, dataset_directory):
    from blockweaver import open_dataset

    dataset = open_dataset(dataset_directory)
    if dataset.chain_id != 1:
        raise ValueError("Dataset locale non Ethereum mainnet")
    numbers = sorted(
        {
            r["integers"]["included_at_block_height"]
            for r in sample
            if (r["integers"]["included_at_block_height"] or 0) > 0
        }
    )
    blocks = (
        pd.read_parquet(
            dataset.data_path,
            columns=["block_number", "timestamp", "base_fee_per_gas"],
            filters=[("block_number", "in", numbers)],
        )
        if numbers
        else pd.DataFrame(columns=["block_number", "timestamp", "base_fee_per_gas"])
    )
    blocks = {int(r.block_number): r for r in blocks.itertuples()}
    results = []
    for row in sample:
        values = row["integers"]
        height = values["included_at_block_height"]
        block = blocks.get(height)
        record = {"hash": row["raw"]["hash"], "height": height}
        if not height or height <= 0:
            record["status"] = "inclusion_unresolved"
        elif block is None:
            record["status"] = "block_not_in_local_dataset"
        else:
            base = int(block.base_fee_per_gas)
            record.update(
                timestamp_matches=values["included_block_timestamp_ms"]
                == int(block.timestamp) * 1000,
                fee_cap_eligible=values["gas_fee_cap"] >= base,
                effective_tip_wei=min(values["gas_tip_cap"], values["gas_fee_cap"] - base)
                if values["gas_fee_cap"] >= base
                else None,
            )
            record["status"] = (
                "aggregate_consistent"
                if record["timestamp_matches"] and record["fee_cap_eligible"]
                else "mismatch"
            )
        results.append(record)
    return {
        "dataset_id": str(dataset.dataset_id),
        "chain_id": dataset.chain_id,
        "dataset_sha256": sha256(dataset.data_path),
        "rows": results,
        "limit": (
            "Solo timestamp e ammissibilità; nessun hash di blocco o ricevuta "
            "nel Parquet aggregato."
        ),
    }


def reconcile_rpc(sample, store, rpc_url, limit=6):
    """Riscontro corrente, non prova dell'assenza di riorganizzazioni storiche."""
    if not 1 <= limit <= 6:
        raise ValueError("Il pilota riconcilia da una a sei transazioni")

    def rpc(method, params):
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        name = (
            "rpc_" + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() + ".json"
        )
        path = store.fetch(rpc_url, name, 1024**2, payload=json.dumps(body).encode())
        reply = json.loads(path.read_text())
        if not isinstance(reply, dict) or reply.get("error") or "result" not in reply:
            raise ValueError("Risposta RPC non valida; vedere la cache")
        return reply["result"]

    if exact_int(rpc("eth_chainId", [])) != 1:
        raise ValueError("RPC di una chain diversa")
    eligible = [r for r in sample if (r["integers"]["included_at_block_height"] or 0) > 0]
    # Include prima un caso oltre mezzanotte, quando presente.
    eligible.sort(key=lambda r: ("after_midnight" not in r["strata"], r["raw"]["hash"]))
    if len(eligible) > limit:
        eligible = (
            [eligible[i * (len(eligible) - 1) // (limit - 1)] for i in range(limit)]
            if limit > 1
            else eligible[:1]
        )
    results = []
    for row in eligible:
        tx_hash = row["raw"]["hash"]
        record = {"hash": tx_hash, "checked_at": utc_now()}
        try:
            tx = rpc("eth_getTransactionByHash", [tx_hash])
            receipt = rpc("eth_getTransactionReceipt", [tx_hash])
            if tx is None or receipt is None:
                record["status"] = "unresolved_null_rpc"
            else:
                height = row["integers"]["included_at_block_height"]
                block = rpc("eth_getBlockByHash", [receipt["blockHash"], False])
                canonical = rpc("eth_getBlockByNumber", [hex(height), False])
                if block is None or canonical is None:
                    raise ValueError("Blocco RPC non disponibile")
                values = row["integers"]
                checks = {
                    "transaction_hash": tx["hash"].lower()
                    == tx_hash.lower()
                    == receipt["transactionHash"].lower(),
                    "block_height": exact_int(tx["blockNumber"])
                    == exact_int(receipt["blockNumber"])
                    == exact_int(block["number"])
                    == height,
                    "block_hash": tx["blockHash"]
                    == receipt["blockHash"]
                    == block["hash"]
                    == canonical["hash"],
                    "block_contains_tx": tx_hash.lower()
                    in {h.lower() for h in block["transactions"]},
                    "block_timestamp": exact_int(block["timestamp"]) * 1000
                    == values["included_block_timestamp_ms"],
                    "sender": tx["from"].lower() == row["raw"]["from"].lower(),
                    "nonce": exact_int(tx["nonce"]) == values["nonce"],
                    "gas": exact_int(tx["gas"]) == values["gas"],
                    "fee_cap": exact_int(tx["maxFeePerGas"]) == values["gas_fee_cap"],
                    "tip_cap": exact_int(tx["maxPriorityFeePerGas"]) == values["gas_tip_cap"],
                    "tx_type": exact_int(tx["type"]) == 2,
                    "receipt_status": exact_int(receipt["status"]) in {0, 1},
                    "effective_gas_price": exact_int(receipt["effectiveGasPrice"])
                    == min(
                        values["gas_fee_cap"],
                        exact_int(block["baseFeePerGas"]) + values["gas_tip_cap"],
                    ),
                }
                record.update(
                    checks=checks,
                    receipt_status=exact_int(receipt["status"]),
                    status="confirmed" if all(checks.values()) else "mismatch",
                )
        except (OSError, ValueError, KeyError, TypeError) as error:
            record.update(status="unresolved_error", error_type=type(error).__name__)
        results.append(record)
    return results


def parse_summary(text):
    result = {}
    for key, label in (
        ("unique", "Unique transactions"),
        ("included", "Included on-chain"),
        ("not_included", "Not included"),
    ):
        match = re.search(re.escape(label) + r":\s*([\d,]+)", text)
        result[key] = int(match[1].replace(",", "")) if match else None
    result["types"] = {
        kind: int(number.replace(",", ""))
        for kind, number in re.findall(r"^\|\s*(\d+)\s*\|\s*([\d,]+)", text, re.MULTILINE)
    }
    return result


def findings_markdown(report):
    audit = report.get("audit")
    lines = [
        "# Fase 1 — Audit Flashbots",
        "",
        f"Aggiornato: {report['checked_at']}.",
        "",
        "Pilota: Ethereum mainnet, 19 luglio 2026. Budget cumulativo 150 MiB; spazio locale 1 GiB.",
        "",
    ]
    if audit is None:
        lines += ["**Audit reale non eseguito:** acquisizione del CSV non disponibile.", ""]
    else:
        lines += [
            f"Ambito realmente letto: `{audit['scope']}`. "
            f"SHA-256 ZIP: `{audit['archive_sha256']}`.",
            "",
            "| Controllo | Risultato |",
            "| --- | ---: |",
        ]
        lines += [f"| {key} | {value} |" for key, value in audit["counts"].items()]
        lines += [
            "",
            f"Picco memoria del solo chunk grezzo: {audit['peak_raw_chunk_bytes']:,} byte "
            "(non RSS totale).",
            "Massimo RSS del processo: "
            f"{audit.get('process_peak_rss_bytes', 'non misurato')} byte; "
            "comprende anche le operazioni precedenti nello stesso kernel.",
            f"Minuti senza osservazioni: {audit['empty_minutes']}; "
            f"massimo consecutivo: {audit['max_consecutive_empty_minutes']}.",
            "Questi valori nel prefisso di 1.000 righe non misurano la copertura della giornata.",
            "",
            f"Campione pulito: {len(audit['sample'])} hash. Regola: {audit['sample_rule']}.",
            "",
            "| Ora UTC | Righe osservate |",
            "| --- | ---: |",
        ]
        lines += [f"| {hour:02d} | {number} |" for hour, number in enumerate(audit["hourly_utc"])]
        lines += ["", "## Tipi e sentinelle", "", "| Tipo | Righe |", "| --- | ---: |"]
        lines += [f"| {kind} | {number} |" for kind, number in audit["types"].items()]
        lines += ["", "| Codifica inclusione | Righe |", "| --- | ---: |"]
        lines += [f"| {key} | {value} |" for key, value in audit["inclusion_sentinels"].items()]
        lines += [
            "",
            "## Campi realmente osservati",
            "",
            "Null: stringa vuota, `null`, `NULL`, `\\N`. Gli zeri sono contati separatamente.",
            "",
            "| Campo | Null | Zero | Interi non validi | Disponibilità |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
        lines += [
            f"| {key} | {value.get('null', 0)} | {value.get('zero', '—')} | "
            f"{value.get('invalid_integer', 0)} | {value['availability']} |"
            for key, value in audit["fields"].items()
        ]
        lines += [
            "",
            "Interi, minimi e massimi esatti sono salvati in JSON; le fee sono in wei/gas.",
            "`to` vuoto può indicare creazione di contratto; non basta per dichiarare un errore.",
            "Sender/nonce condivisi indicano alternative osservate, non sostituzioni dimostrate.",
        ]
        if audit["fields"]["sources"].get("null", 0) == audit["counts"]["rows"]:
            lines += [
                "**Sources vuoto in tutte le righe:** nessuna attribuzione per fonte disponibile."
            ]
        declared = parse_summary(report.get("source", {}).get("summary_text", ""))
        lines += ["", "## Confronto con il summary della fonte", ""]
        lines += [f"Conteggi dichiarati (non verità indipendente): `{declared}`."]
        if declared["unique"] is not None:
            listed = sum(declared["types"].values())
            missing_types = {k: v for k, v in audit["types"].items() if k not in declared["types"]}
            lines += [
                f"Totale dichiarato meno somma dei tipi elencati: {declared['unique'] - listed}.",
                f"Tipi presenti nel CSV ma non elencati nel summary: `{missing_types}`.",
                "Il confronto dei totali ha senso soltanto dopo una scansione completa.",
            ]
            if audit["scope"] == "full_day":
                lines += [
                    "",
                    "| Metrica | Dichiarato | Misurato |",
                    "| --- | ---: | ---: |",
                    f"| Hash unici | {declared['unique']} | "
                    f"{audit['counts']['unique_valid_hash']} |",
                    f"| Inclusione registrata | {declared['included']} | "
                    f"{audit['counts']['inclusion_recorded']} |",
                    f"| Esito non accertato | {declared['not_included']} | "
                    f"{audit['counts']['inclusion_unresolved']} |",
                ]
    local = report.get("local")
    rpc = report.get("rpc", [])
    local_status = dict(Counter(r["status"] for r in local["rows"])) if local else "non eseguito"
    rpc_status = dict(Counter(r["status"] for r in rpc)) if rpc else "non eseguito"
    lines += [
        "",
        "## Collegamento ai blocchi e ricevute",
        "",
        f"Riscontro locale: {local_status}.",
        f"Riscontro RPC: {rpc_status}.",
        "nessuna ricevuta verificata"
        if not rpc
        else "La cache RPC conserva la data di acquisizione in acquisition.json.",
        "",
        "Il Parquet locale aggregato non certifica l'inclusione di una singola transazione.",
        "Un revert è comunque un'inclusione con pagamento. "
        "Zero/nulli indicano esito non accertato, non fallimento definitivo.",
        "I ritardi negativi restano nel campione: il timestamp del blocco "
        "non è l'istante di ricezione.",
        "Le inclusioni e i ritardi sono esiti successivi, "
        "mai input disponibili alla prima osservazione.",
        "Le combinazioni di sources non forniscono gli arrivi per singola fonte; "
        "il sourcelog non viene scaricato.",
        "Nessuna ricostruzione della mempool, scelta di penalità, "
        "stima di q o valutazione di controllo.",
        "",
        "## Stato e prossima azione",
        "",
    ]
    ready = (
        audit is not None
        and audit["scope"] == "full_day"
        and audit["counts"].get("rows", 0) > 0
        and audit["counts"].get("wrong_or_missing_chain", 0) == 0
        and audit["counts"].get("invalid_hash", 0) == 0
        and audit["counts"].get("conflicting_duplicate_hash", 0) == 0
        and audit["counts"].get("delay_formula_mismatch", 0) == 0
        and audit["counts"].get("clean_type2_rows", 0) > 0
        and local is not None
        and any(r["status"] == "aggregate_consistent" for r in local["rows"])
        and all(
            r["status"] in {"aggregate_consistent", "inclusion_unresolved"} for r in local["rows"]
        )
        and any(r["status"] == "confirmed" for r in rpc)
        and all(r["status"] == "confirmed" for r in rpc)
    )
    lines += [
        "Controlli pilota eseguiti; discutere le anomalie prima della fase 2."
        if ready
        else "**Fase 1 ancora aperta:** completare i riscontri mancanti "
        "prima di usare i dati per stimare q.",
        "",
    ]
    lines += [f"- {issue}" for issue in report.get("issues", [])]
    lines += [
        "",
        f"Byte HTTP addebitati (conservativi dopo interruzioni): {report['charged_bytes']:,}.",
        f"Spazio locale misurato prima del report: {report['disk_bytes']:,} byte.",
        "",
        "Fonti: indice e summary salvati con provenienza in acquisition.json; "
        "schema CSV e convenzione dei ritardi:",
        "https://github.com/flashbots/mempool-dumpster/blob/main/README.md",
        "",
    ]
    return "\n".join(lines)
