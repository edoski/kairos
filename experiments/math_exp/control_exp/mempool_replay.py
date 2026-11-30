"""Fase 2: replay della parte osservata, senza rete, modelli o etichette future.

Il CSV viene ordinato su disco; in RAM resta solo lo stato corrente. Le fee restano
interi Python esatti (TEXT in SQLite). Le convenzioni sono spiegate nel notebook.
"""

from __future__ import annotations

import heapq
import sqlite3
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import pandas as pd

from experiments.math_exp.control_exp.mempool_audit import (
    ADDRESS_RE,
    HASH_RE,
    csv_chunks,
    exact_int,
    sha256,
)


class ObservedTx(NamedTuple):
    tx_hash: str
    sender: str
    nonce: int
    observed_ms: int
    gas: int
    tip_cap: int
    fee_cap: int
    tx_type: int


def load_blocks(dataset_directory, start_ms, end_ms):
    """Verifica l'autorità Blockweaver; conserva anche eventuali blocchi vuoti."""
    from blockweaver import open_dataset

    dataset = open_dataset(dataset_directory)
    if dataset.chain_id != 1:
        raise ValueError("Atteso Ethereum mainnet")
    frame = pd.read_parquet(
        dataset.data_path,
        columns=["block_number", "timestamp"],
        filters=[("timestamp", ">=", start_ms // 1000), ("timestamp", "<", end_ms // 1000)],
    ).sort_values("block_number")
    blocks = {int(row.block_number): int(row.timestamp) * 1000 for row in frame.itertuples()}
    validate_blocks(blocks)
    return blocks, {
        "dataset_id": str(dataset.dataset_id),
        "dataset_sha256": sha256(dataset.data_path),
        "chain_id": dataset.chain_id,
    }


def validate_blocks(blocks):
    items = list(blocks.items())
    if not items or any(h <= 0 or t <= 0 for h, t in items):
        raise ValueError("Blocchi assenti o identificatori/timestamp non positivi")
    if any(h1 != h0 + 1 or t1 <= t0 for (h0, t0), (h1, t1) in zip(items, items[1:], strict=False)):
        raise ValueError("Servono blocchi consecutivi, ordinati e timestamp crescenti")


@contextmanager
def chronological_events(archive, blocks, *, store, max_rows=None):
    """Prepara due flussi: arrivi e inclusioni allineate a un blocco locale.

    Un esito incoerente viene messo da parte senza cancellare il relativo arrivo.
    Nessuna selezione per tipo, esito, ritardo o fee. Hash duplicati: stop esplicito.
    Il database temporaneo viene eliminato anche in caso di errore.
    """
    validate_blocks(blocks)
    counts = Counter()
    examples = []
    with TemporaryDirectory(prefix="phase2-", dir=store.directory) as temporary:
        connection = sqlite3.connect(Path(temporary) / "events.sqlite")
        try:
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute("PRAGMA cache_size=-16384")
            # Limita anche la crescita del database, senza affidarsi solo a una misura finale.
            page_size = connection.execute("PRAGMA page_size").fetchone()[0]
            free_bytes = store.local_limit - store.disk_bytes() - 16 * 1024**2
            if free_bytes < page_size:
                raise ValueError("Spazio locale insufficiente per il replay")
            connection.execute(f"PRAGMA max_page_count={free_bytes // page_size}")
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute(
                "CREATE TABLE tx (hash TEXT PRIMARY KEY, sender TEXT, nonce TEXT, "
                "observed INTEGER, gas TEXT, tip TEXT, cap TEXT, type INTEGER, "
                "height INTEGER, included INTEGER)"
            )
            for chunk in csv_chunks(archive, max_rows=max_rows):
                records = []
                for raw in chunk.to_dict("records"):
                    counts["rows"] += 1
                    tx_hash, sender = raw["hash"].lower(), raw["from"].lower()
                    try:
                        observed, chain, nonce, gas, tip, cap, tx_type = (
                            exact_int(raw[name])
                            for name in (
                                "timestamp_ms",
                                "chain_id",
                                "nonce",
                                "gas",
                                "gas_tip_cap",
                                "gas_fee_cap",
                                "tx_type",
                            )
                        )
                        if (
                            not HASH_RE.fullmatch(tx_hash)
                            or not ADDRESS_RE.fullmatch(sender)
                            or chain != 1
                            or observed is None
                            or observed <= 0
                            or any(v is None or v < 0 for v in (nonce, gas, tip, cap, tx_type))
                            or gas == 0
                        ):
                            raise ValueError("Campi di osservazione non validi")
                    except ValueError:
                        counts["invalid_observation"] += 1
                        if len(examples) < 10:
                            examples.append({"hash": tx_hash, "reason": "invalid_observation"})
                        continue
                    height = included = None
                    try:
                        h = exact_int(raw["included_at_block_height"])
                        t = exact_int(raw["included_block_timestamp_ms"])
                        if h in (None, 0) and t in (None, 0):
                            counts["unresolved_outcome"] += 1
                        elif h not in blocks or blocks[h] != t:
                            raise ValueError("Inclusione non allineata ai blocchi locali")
                        else:
                            height, included = h, t
                            counts["aligned_inclusion"] += 1
                            if t < observed:
                                counts["negative_delay"] += 1
                    except ValueError:
                        counts["quarantined_outcome"] += 1
                        if len(examples) < 10:
                            examples.append({"hash": tx_hash, "reason": "unaligned_outcome"})
                    records.append(
                        (
                            tx_hash,
                            sender,
                            str(nonce),
                            observed,
                            str(gas),
                            str(tip),
                            str(cap),
                            tx_type,
                            height,
                            included,
                        )
                    )
                try:
                    connection.executemany("INSERT INTO tx VALUES (?,?,?,?,?,?,?,?,?,?)", records)
                    connection.commit()
                    store.check_space()
                except sqlite3.IntegrityError as error:
                    raise ValueError("Hash duplicato: risolvere prima del replay") from error
            connection.execute("CREATE INDEX arrivals ON tx(observed, hash)")
            connection.execute("CREATE INDEX inclusions ON tx(included, hash)")
            store.check_space()

            def arrivals():
                for row in connection.execute(
                    "SELECT hash,sender,nonce,observed,gas,tip,cap,type FROM tx "
                    "ORDER BY observed,hash"
                ):
                    tx_hash, sender, nonce, observed, gas, tip, cap, tx_type = row
                    tx = ObservedTx(
                        tx_hash, sender, int(nonce), observed, int(gas), int(tip), int(cap), tx_type
                    )
                    yield observed, tx

            def inclusions():
                for t, h, tx_hash, sender, nonce in connection.execute(
                    "SELECT included,height,hash,sender,nonce FROM tx "
                    "WHERE included IS NOT NULL ORDER BY included,hash"
                ):
                    yield t, (h, tx_hash, sender, int(nonce))

            yield arrivals, inclusions, {"counts": dict(counts), "examples": examples}
        finally:
            connection.close()


class MempoolReplay:
    """Un solo replay cronologico. Ogni snapshot contiene soltanto informazioni as-of.

    Non elegge un vincitore fra hash con stesso sender/nonce: sono alternative.
    Il massimo nonce incluso osservato dà solo un limite inferiore al nonce chain.
    shortcut: niente stato account completo, eseguibilità sempre incerta finché
    non saranno disponibili nonce/balance storici e tutte le inclusioni on-chain.
    """

    def __init__(self, arrivals, inclusions, *, latency_ms, ttl_ms, start_ms, warmup_ms):
        if latency_ms < 0 or ttl_ms <= 0 or warmup_ms < 0:
            raise ValueError("Latenza/warmup non negativi e TTL positivo richiesti")
        self.latency_ms = latency_ms
        self.ttl_ms = ttl_ms
        self.start_ms = start_ms
        self.warmup_ms = warmup_ms
        events = heapq.merge(
            ((t, 1, tx) for t, tx in arrivals),
            ((t + latency_ms, 0, outcome) for t, outcome in inclusions),
            key=lambda event: event[:2],
        )
        self.events = iter(events)
        self.next_event = next(self.events, None)
        self.pending = {}
        self.groups = defaultdict(dict)
        self.nonce_floor = {}
        self.expirations = []
        self.counts = Counter()
        self.last_cutoff = start_ms - 1
        self.last_parent = 0

    def _remove(self, tx_hash):
        tx = self.pending.pop(tx_hash, None)
        if tx is not None:
            nonces = self.groups[tx.sender]
            nonces[tx.nonce].remove(tx_hash)
            if not nonces[tx.nonce]:
                del nonces[tx.nonce]
            if not nonces:
                del self.groups[tx.sender]
        return tx

    def _expire(self, time):
        while self.expirations and self.expirations[0][0] <= time:
            _, tx_hash = heapq.heappop(self.expirations)
            if self._remove(tx_hash) is not None:
                self.counts["expired_by_ttl"] += 1

    def advance(self, parent_height, parent_timestamp_ms):
        """Inclusioni prima degli arrivi a parità di tempo; cutoff inclusivo.

        TTL: si esclude age >= TTL, senza supporre un'espulsione reale. L'esito
        irrisolto non cambia la regola: anche un'inclusione futura può essere ignota.
        """
        cutoff = parent_timestamp_ms + self.latency_ms
        if cutoff < self.last_cutoff or parent_height <= self.last_parent:
            raise ValueError("Origini richieste fuori ordine cronologico")
        while self.next_event is not None and self.next_event[0] <= cutoff:
            time, kind, value = self.next_event
            self._expire(time)
            if kind == 0:
                height, tx_hash, sender, nonce = value
                if height > parent_height:
                    raise ValueError("Inclusione futura rispetto al parent")
                self.counts["inclusion_events"] += 1
                floor = max(self.nonce_floor.get(sender, 0), nonce + 1)
                self.nonce_floor[sender] = floor
                self._remove(tx_hash)
                # Includere nonce n consuma anche la possibilità di eseguire nonce <= n.
                for n in [n for n in self.groups.get(sender, {}) if n < floor]:
                    for alternative in list(self.groups[sender][n]):
                        self._remove(alternative)
                        self.counts["removed_nonce_consumed"] += 1
            else:
                tx = value
                self.counts["arrival_events"] += 1
                if tx.nonce < self.nonce_floor.get(tx.sender, 0):
                    self.counts["arrival_nonce_already_consumed"] += 1
                else:
                    self.pending[tx.tx_hash] = tx
                    self.groups[tx.sender].setdefault(tx.nonce, set()).add(tx.tx_hash)
                    heapq.heappush(self.expirations, (time + self.ttl_ms, tx.tx_hash))
            self.next_event = next(self.events, None)
        self._expire(cutoff)
        self.last_cutoff, self.last_parent = cutoff, parent_height
        return self.summary(parent_height, parent_timestamp_ms)

    def summary(self, parent_height, parent_timestamp_ms):
        """Audit dello stato, non feature engineering o dataset d'inclusione (fase 3)."""
        status = Counter()
        group_count = sum(len(nonces) for nonces in self.groups.values())
        for sender, nonces in self.groups.items():
            floor = self.nonce_floor.get(sender)
            if floor is None:
                status["nonce_no_anchor_groups"] += len(nonces)
                continue
            first_gap = floor
            while first_gap in nonces:
                first_gap += 1
            status["nonce_contiguous_from_lower_bound_groups"] += sum(n < first_gap for n in nonces)
            status["nonce_observed_gap_groups"] += sum(n > first_gap for n in nonces)
        return {
            "parent_height": parent_height,
            "parent_timestamp_ms": parent_timestamp_ms,
            "cutoff_ms": self.last_cutoff,
            "warmup_complete": self.last_cutoff >= self.start_ms + self.warmup_ms,
            "observed_hashes": len(self.pending),
            "sender_nonce_groups": group_count,
            "alternative_hashes": len(self.pending) - group_count,
            "nonce_no_anchor_groups": status["nonce_no_anchor_groups"],
            "nonce_contiguous_from_lower_bound_groups": status[
                "nonce_contiguous_from_lower_bound_groups"
            ],
            "nonce_observed_gap_groups": status["nonce_observed_gap_groups"],
            "executability_uncertain_groups": group_count,
            "type2_hashes": sum(tx.tx_type == 2 for tx in self.pending.values()),
            "max_observed_age_ms": max(
                (self.last_cutoff - tx.observed_ms for tx in self.pending.values()), default=0
            ),
            **{
                name: self.counts[name]
                for name in (
                    "arrival_events",
                    "inclusion_events",
                    "arrival_nonce_already_consumed",
                    "removed_nonce_consumed",
                    "expired_by_ttl",
                )
            },
        }

    def audit_sample(self, limit=5):
        """Esempi deterministici senza colonne d'esito, per l'ispezione manuale."""
        return [
            {
                **tx._asdict(),
                "age_ms": self.last_cutoff - tx.observed_ms,
                "nonce_lower_bound": self.nonce_floor.get(tx.sender),
                "same_nonce_hashes": len(self.groups[tx.sender][tx.nonce]),
                "executability_uncertain": True,
            }
            for tx in sorted(self.pending.values(), key=lambda tx: (tx.observed_ms, tx.tx_hash))[
                :limit
            ]
        ]
