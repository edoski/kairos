"""Synthetic, offline Blockweaver fixture. No RPC calls or real chain observations."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import polars as pl
from blockweaver import open_dataset
from blockweaver._contract import plan_features
from blockweaver._corpus import _canonical_json

from kairos.temporal import _forming_child_base_fee

FIXTURE_ID = "00000000-0000-4000-8000-000000000045"


def make_fixture(root: Path) -> Path:
    """Write 45 uneven UTC days with exactly 20 predecessors and five successors."""
    directory = root / "datasets" / FIXTURE_ID
    directory.mkdir(parents=True)
    path = directory / "blocks.parquet"
    start = int(np.datetime64("2027-01-01T00:00:00").astype("i8"))
    days = [d * 86400 + np.arange(44 + d % 7) * 12 for d in range(45)]
    ts = (
        start + 11 + np.concatenate([np.arange(-20, 0) * 12, *days, 45 * 86400 + np.arange(5) * 12])
    )
    n = len(ts)
    first, last = 30_000_000, 30_000_000 + n - 1
    rng = np.random.default_rng(2026)
    limit = 60_000_001
    used = rng.integers(6_000_000, 55_000_000, size=n)
    fees = [120_000_000]
    for gas in used[:-1]:
        fees.append(_forming_child_base_fee(fees[-1], int(gas), limit))
    median = rng.integers(0, 40_000_000, size=n)
    blocks = pl.DataFrame(
        {
            "block_number": np.arange(first, last + 1),
            "timestamp": ts,
            "base_fee_per_gas": fees,
            "gas_used": used,
            "gas_limit": np.full(n, limit),
            "tx_count": rng.integers(1, 260, size=n),
            "effective_priority_fee_per_gas_p50": median,
            "effective_priority_fee_per_gas_p90": median + rng.integers(1, 300_000_000, size=n),
        }
    )
    blocks.write_parquet(path)
    plan = plan_features(blocks.columns[1:])
    target = "0x" + sha256(b"synthetic timing fixture").hexdigest()
    manifest = dict(
        dataset_id=FIXTURE_ID,
        tool_version="0.3.4+fixture",
        completed_at="2027-02-15T01:00:00Z",
        chain=dict(name="ethereum", chain_id=1),
        source=dict(type="rpc", provider="fixture", verifier="fixturecheck"),
        requested_range={"kind": "block", "from": first, "to": last},
        resolved_range=dict(
            from_block=first, to_block=last, from_timestamp=int(ts[0]), to_timestamp=int(ts[-1])
        ),
        schema=plan.schema_document(),
        acquisition_plan=plan.document(),
        row_count=n,
        output=dict(
            filename=path.name,
            format="parquet",
            bytes=path.stat().st_size,
            sha256=sha256(path.read_bytes()).hexdigest(),
        ),
        target_hash=target,
        finalized_anchor=dict(tag="finalized", block_number=last, block_hash=target),
        verification=dict(
            primary_chain_id=1,
            verifier_chain_id=1,
            target_agreement=True,
            sampled_blocks=[first, last],
        ),
    )
    (directory / "manifest.json").write_bytes(_canonical_json(manifest))
    return open_dataset(directory).path
