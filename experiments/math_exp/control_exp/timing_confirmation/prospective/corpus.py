"""Validate the whole dataset and take exactly the support of the fixed 45 UTC days."""

import hashlib
import json
from datetime import UTC, datetime

import numpy as np
import polars as pl
from blockweaver import BlockweaverError, open_dataset

from kairos.corpus import BlockFrame

from ...distributional_bellman.combination import immediate
from ...distributional_bellman.study import END, START, prospective_rows
from ...paper_timing_cohort import DATASET_ID
from ..paired import DATES

T0, T1 = int(START.timestamp()), int(END.timestamp())
FIXTURE_ID = "00000000-0000-4000-8000-000000000045"
FIXTURE_MANIFEST = "cccfd99f3d319d85ec7cd26d34ddbef76f08883a6b649f60b9efb8506f3aaed7"
FIXTURE_DATA = "2e7748d09d54acc8bbc7461172d63e23c20fe41f462fac3294cbb89aeae8595a"


def check_window(frame):
    if not len(frame) or "block_number" not in frame:
        raise ValueError("Corpus vuoto o senza altezze")
    height = frame["block_number"]
    extent = f"altezze {height[0]}–{height[-1]}"
    try:
        BlockFrame(frame, 1)
    except ValueError as exc:
        raise ValueError(f"Schema incompatibile, {extent}. {exc}") from exc
    if height.null_count():
        pos = int(height.is_null().arg_true()[0])
        raise ValueError(f"Altezza assente alla riga {pos}, {extent}")
    h = height.to_numpy()
    ts = frame["timestamp"].to_numpy()
    candidates = np.unique(h[(ts >= T0) & (ts < T1)])
    issues, ranges = [], []

    def flag(reason, first, last=None):
        if len(first):
            issues.append(f"{reason} alle altezze {first[:4].tolist()} (n={len(first)})")
            ranges.append((first, first if last is None else last))

    def stop_if_invalid():
        if not issues:
            return
        # A defect at b can invalidate origins b-5 through b+20. Count the union once.
        covered = np.zeros(len(candidates) + 1, dtype=int)
        for left, right in ranges:
            np.add.at(covered, np.searchsorted(candidates, left - 5), 1)
            np.add.at(covered, np.searchsorted(candidates, right + 20, side="right"), -1)
        n = int(np.count_nonzero(covered.cumsum()[:-1]))
        raise ValueError(
            " | ".join(issues + [f"origini osservate coinvolte {n}/{len(candidates)}"])
        )

    for col in frame.columns:
        if frame[col].null_count():
            flag(f"{col} non disponibile", h[frame[col].is_null().to_numpy()])
    flag("duplicati", np.unique(h[height.is_duplicated().to_numpy()]))
    jumps = np.diff(h)
    gaps = np.flatnonzero(jumps > 1)
    flag("buchi da", h[gaps] + 1, h[gaps + 1] - 1)
    flag("ordine invertito", h[1:][jumps < 0])
    flag("timestamp non crescente", h[1:][np.diff(ts) <= 0])
    blocks = frame.to_pandas()
    for col in ("timestamp", "tx_count", "effective_priority_fee_per_gas_p50"):
        flag(f"{col} negativo", h[blocks[col] < 0])
    flag(
        "P90 inferiore a P50",
        h[blocks.effective_priority_fee_per_gas_p90 < blocks.effective_priority_fee_per_gas_p50],
    )
    flag(
        "gas non valido",
        h[(blocks.gas_limit < 2) | (blocks.gas_used < 0) | (blocks.gas_used > blocks.gas_limit)],
    )
    flag("base fee non positiva", h[blocks.base_fee_per_gas <= 0])
    stop_if_invalid()
    # The price at each next height must follow from its parent alone.
    try:
        expected = immediate(blocks, np.arange(len(blocks) - 1)) if len(blocks) > 1 else []
    except OverflowError as exc:
        raise ValueError(f"Base fee calcolata fuori da Int64, {extent}") from exc
    flag(
        "base fee del figlio incoerente con EIP-1559",
        h[1:][blocks.base_fee_per_gas.to_numpy()[1:] != expected],
    )
    if not len(candidates):
        raise ValueError(f"Nessun parent nella finestra, {extent}")
    left, right = np.searchsorted(ts, [T0, T1])
    if left < 20:
        flag("contesto di 20 blocchi incompleto", np.arange(h[left] - 20, h[0]))
    if len(h) - right < 5:
        flag("cinque esiti incompleti", np.arange(h[-1] + 1, h[right - 1] + 6))
    missing = np.setdiff1d(DATES.astype("i8"), ts[left:right] // 86400)
    if len(missing):
        days = missing.astype("datetime64[D]").astype(str).tolist()
        after = np.searchsorted(ts, missing * 86400).clip(max=len(h) - 1)
        flag(f"giorni UTC assenti {days}, frontiera", h[after])
    stop_if_invalid()
    rows = prospective_rows(blocks)
    return blocks.iloc[rows[0] - 20 : rows[-1] + 6].reset_index(drop=True)


def check_identity(meta, fixture, now):
    bounds = meta["resolved_range"]
    data_sha = meta["output"]["sha256"]
    declared = "fixture" in (meta["tool_version"] + str(meta["source"])).lower()
    if fixture:
        if meta["dataset_id"] != FIXTURE_ID or not declared or data_sha != FIXTURE_DATA:
            raise ValueError("Fixture sintetica diversa da quella registrata")
    elif declared or meta["dataset_id"] == FIXTURE_ID or data_sha == FIXTURE_DATA:
        raise ValueError("Fixture sintetica vietata in conferma reale")
    if meta["dataset_id"] == DATASET_ID or meta["chain"]["chain_id"] != 1:
        raise ValueError("Serve un nuovo Corpus Ethereum mainnet (chain ID 1)")
    if meta["output"]["format"] != "parquet":
        raise ValueError("Serve blocks.parquet")
    anchor = meta["finalized_anchor"]
    if anchor["tag"] != "finalized" or anchor["block_number"] < bounds["to_block"]:
        raise ValueError(f"Finalizzazione insufficiente fino all'altezza {bounds['to_block']}")
    if anchor["block_number"] == bounds["to_block"] and anchor["block_hash"] != meta["target_hash"]:
        raise ValueError(f"Hash incoerente all'altezza finalizzata {bounds['to_block']}")
    completed = datetime.fromisoformat(meta["completed_at"]).timestamp()
    if completed < bounds["to_timestamp"] or (not fixture and completed > now):
        raise ValueError(f"Data di export incoerente per l'altezza {bounds['to_block']}")


def load_corpus(directory, *, fixture=False):
    now = datetime.now(UTC).timestamp()
    if not fixture and now < T1:
        raise ValueError("Finestra aperta fino al 15 febbraio 2027, ore 00:00 UTC. Nessuna lettura")
    if fixture and directory.name != FIXTURE_ID:
        raise ValueError("Modalità fixture consentita solo per il Corpus sintetico registrato")
    raw = (directory / "manifest.json").read_bytes()
    signature = hashlib.sha256(raw).hexdigest()
    if fixture and signature != FIXTURE_MANIFEST:
        raise ValueError("Manifest della fixture sintetica non riconosciuto")
    try:
        dataset = open_dataset(directory)
    except BlockweaverError as exc:
        # Blockweaver reports several row failures without heights. Diagnose only, never score.
        path = directory / "blocks.parquet"
        extent = "altezze non disponibili"
        if path.is_file():
            try:
                frame = pl.read_parquet(path)
                check_window(frame)
                extent = f"altezze {frame['block_number'][0]}–{frame['block_number'][-1]}"
            except (ValueError, pl.exceptions.PolarsError) as detail:
                raise ValueError(f"{exc}. {detail}") from exc
        raise ValueError(f"Corpus respinto da Blockweaver, {extent}. {exc}") from exc
    if raw != (directory / "manifest.json").read_bytes():
        raise ValueError("Manifest cambiato durante il controllo")
    meta = json.loads(raw)
    extent = f"altezze {dataset.first_block}–{dataset.last_block}"
    try:
        check_identity(meta, fixture, now)
    except ValueError as exc:
        raise ValueError(f"{exc}, {extent}") from exc
    data = dataset.data_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["output"]["sha256"]:
        raise ValueError(f"SHA-256 del Corpus cambiato, {extent}")
    blocks = check_window(pl.read_parquet(data))
    return blocks, meta, signature
