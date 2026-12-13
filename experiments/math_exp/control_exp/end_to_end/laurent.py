"""Immediate fixed-tip Laurent–Brotcorne–Fortz adaptation on public arrivals."""

from __future__ import annotations

import argparse
import ctypes
import functools
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path("outputs/control_exp/end_to_end")
ALPHAS = (0.80, 0.90, 0.95, 0.99)
DONORS = 100
MAX_TIP = 4_580_902_140
GAS = 21_000
SEED = 20261211


@functools.lru_cache(maxsize=1)
def _load_worker():
    source = Path(__file__).with_name("laurent_queue.cpp")
    build = tempfile.TemporaryDirectory(prefix="kairos-lbf-")
    target = Path(build.name) / "queue.so"
    subprocess.run(
        ["c++", "-std=c++17", "-O3", "-shared", "-fPIC", str(source), "-o", str(target)], check=True
    )
    lib = ctypes.CDLL(str(target))
    arr = np.ctypeslib.ndpointer
    lib.lbf_day.argtypes = [
        arr(dtype=np.int64, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        arr(dtype=np.int64, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        arr(dtype=np.int32, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_int,
        arr(dtype=np.int64, flags="C_CONTIGUOUS"),
    ]
    lib.lbf_day.restype = None
    return lib, build


def thresholds(transactions, blocks, origins, donors=DONORS):
    """Minimum successful fixed tip per scenario, computed against the competitor trace."""
    origins = np.ascontiguousarray(origins, dtype=np.int32)
    tx = np.ascontiguousarray(transactions, dtype=np.int64)
    market = np.ascontiguousarray(blocks, dtype=np.int64)
    if (
        tx.ndim != 2
        or tx.shape[1] != 9
        or market.ndim != 2
        or market.shape[1] != 7
        or not len(origins)
        or donors < 1
        or origins[0] < donors + 4
        or origins[-1] >= len(market)
        or np.any(np.diff(origins) <= 0)
    ):
        raise ValueError("Invalid scenario inputs or insufficient strictly past donor history")
    if (
        np.any(market[:, 2] < GAS)
        or np.any(market[:, 3:6] < 0)
        or np.any(market[:, 3] > market[:, 2])
        or np.any(market[:, 4] > market[:, 2])
        or np.any((market[:, 6] < 0) | (market[:, 6] > 1_000_000))
        or np.any(tx[:, 2] < GAS)
        or np.any(tx[:, :5] < 0)
    ):
        raise ValueError("Invalid gas, capacity, price or sender")
    out = np.empty((len(origins), donors), dtype=np.int64)
    _load_worker()[0].lbf_day(tx, len(tx), market, len(market), origins, len(origins), donors, out)
    return out


def quote(sorted_thresholds, alpha, cap=MAX_TIP):
    """Binary search for the smallest integer fee meeting the empirical chance constraint."""
    n = len(sorted_thresholds)
    if n == 0 or not 0 < alpha <= 1 or cap < 0:
        raise ValueError("Invalid chance constraint")
    required = int(np.ceil(alpha * n))
    fees = np.asarray(sorted_thresholds)

    def successes(q):
        return int(fees.searchsorted(q, side="right"))

    if successes(cap) < required:
        return cap, successes(cap) / n, False
    lo, hi = 0, min(cap, int(fees[-1]))
    while lo < hi:
        mid = (lo + hi) // 2
        if successes(mid) >= required:
            hi = mid
        else:
            lo = mid + 1
    return lo, successes(lo) / n, True


def day_inputs(day, blocks, zip_path):
    """Raw marks are available from arrival onward; receipt heights mature at closure."""
    cols = [
        "timestamp_ms",
        "from",
        "nonce",
        "gas",
        "gas_tip_cap",
        "gas_fee_cap",
        "gas_price",
        "tx_type",
        "chain_id",
        "included_at_block_height",
        "included_block_timestamp_ms",
    ]
    raw = pd.read_csv(zip_path, usecols=cols, dtype={"from": "string"}, low_memory=False)
    raw = raw.loc[(raw.chain_id == 1) & (raw.gas >= GAS)].copy()
    caps = raw[["gas_tip_cap", "gas_fee_cap", "gas_price"]].copy()
    # Abort on overflow: fee ordering must remain exact.
    for col in caps:
        vals = pd.to_numeric(caps[col], errors="raise").fillna(0)
        if vals.max() > np.iinfo(np.int64).max or vals.min() < 0:
            raise ValueError(f"{day}: fee outside int64 range")
        caps[col] = vals.astype("int64")
    dynamic = raw.tx_type >= 2
    tip = np.where(dynamic, caps.gas_tip_cap, caps.gas_price)
    cap = np.where(dynamic, caps.gas_fee_cap, caps.gas_price)
    t = raw.timestamp_ms.to_numpy("int64")
    times = blocks.cutoff_ms.to_numpy("int64")
    start = int(blocks.parent_height.iloc[0])
    arrival = np.searchsorted(times, t)
    expires = np.searchsorted(times, t + 7_200_000)
    mined = raw.included_at_block_height.fillna(0).to_numpy("int64") - start
    in_day = (mined >= 0) & (mined < len(times))
    m = mined.clip(0, len(times) - 1)
    aligned = in_day & (
        raw.included_block_timestamp_ms.to_numpy() == blocks.timestamp.to_numpy()[m] * 1000
    )
    # The archive can report a hash *after* its block. Its identity is only
    # consumed after observation and closure in this observer's event stream.
    known = np.where(aligned, np.maximum(mined, arrival), -1)
    tx = np.column_stack(
        (
            pd.factorize(raw["from"], sort=False)[0],
            raw.nonce,
            raw.gas,
            tip,
            cap,
            arrival,
            expires,
            known,
            np.searchsorted(times - 1000, t),
        )
    ).astype("int64")
    chain = blocks[["base_wei", "next_base_wei", "gas_limit", "gas_used"]].copy()
    chain["next_base_wei"] = chain.next_base_wei.fillna(chain.base_wei)
    obs = aligned & (arrival <= mined)
    groups = pd.DataFrame(
        {
            "n": 1,
            "b": mined[obs],
            "gas": tx[obs, 2],
            "effective": np.minimum(tip[obs], cap[obs] - chain.base_wei.to_numpy()[mined[obs]]),
        }
    )
    groups["transfer"] = (groups.gas == GAS).astype(int)
    by = groups.groupby("b").agg({"n": "sum", "gas": "sum", "effective": "min", "transfer": "sum"})
    by = by.reindex(range(len(blocks))).fillna(0)
    frac = np.divide(by.n.to_numpy(), np.maximum(1, blocks.tx_count.to_numpy())).clip(0, 1)
    public_used = np.rint(chain.gas_used * frac)
    chain["public_capacity"] = chain.gas_limit - chain.gas_used + public_used
    chain["floor"] = by.effective.clip(lower=0).to_numpy()
    variable_gas = by.gas - GAS * by.transfer
    ratio = (public_used.to_numpy() - GAS * by.transfer) / variable_gas.replace(0, np.nan)
    chain["ratio_ppm"] = (ratio.fillna(1).clip(0, 1) * 1_000_000).round().astype(int).to_numpy()
    # Calibration cohort sampled by arrival, independently of the outcome.
    # Starts at the preceding closed parent, within one second of its cutoff.
    parent = arrival - 1
    k = parent.clip(0, len(times) - 1)
    sufficient_cap = cap >= (np.ceil(chain.next_base_wei.to_numpy()[k] * (1.125**4) + 10) + tip)
    matched = (parent >= 0) & (parent + 5 < len(times)) & (t <= times[k] + 1000)
    matched &= (raw.tx_type.to_numpy() == 2) & (tx[:, 2] == GAS) & sufficient_cap
    # Include only first visible arrival per sender/nonce in the diagnostic.
    order = np.argsort(t, kind="stable")
    unique = ~pd.DataFrame(tx[order, :2]).duplicated().to_numpy()
    fresh = np.zeros(len(tx), dtype=bool)
    fresh[order[unique]] = True
    matched &= fresh & ~(aligned & (mined <= parent))
    actual = pd.DataFrame(
        {
            "local": parent[matched],
            "tip": tip[matched],
            "mined": mined[matched],
            "resolved": aligned[matched],
        }
    )
    return tx, chain.to_numpy("int64"), actual


def run_day(day, pilot=False):
    mode = OUTPUT / "laurent"
    mode.mkdir(parents=True, exist_ok=True)
    blocks = pd.read_parquet(OUTPUT / "cohort/blocks.parquet", filters=[("day", "==", day)])
    blocks = blocks.sort_values("parent_height").reset_index(drop=True)
    starts = pd.read_parquet(OUTPUT / "cohort/episodes.parquet", filters=[("day", "==", day)])
    starts = starts.sort_values("parent_height").reset_index(drop=True)
    raw = list(Path("outputs/control_exp/phase7_6/days").glob(f"{day}/{day}.csv.zip"))
    if not raw:
        raw = list(Path("outputs/control_exp/mempool_pilot").glob(f"{day}/{day}.csv.zip"))
    if len(raw) != 1 or not len(starts) or np.any(np.diff(blocks.parent_height) != 1):
        raise ValueError(f"Incomplete local input for {day}")
    before = time.monotonic()
    tx, chain, attempts = day_inputs(day, blocks, raw[0])
    origins = (starts.parent_height - blocks.parent_height.iloc[0]).to_numpy()
    if pilot:
        origins = origins[:8]
        starts = starts.iloc[:8]
    threshold = thresholds(tx, chain, origins)
    rows = []
    observed = []
    convergence = []
    for h, origin, sample in zip(origins, starts.parent_height, threshold, strict=True):
        sorted_fees = np.sort(sample)
        for alpha in ALPHAS:
            q, prob, feasible = quote(sorted_fees, alpha)
            rows.append((int(origin), day, alpha, q, feasible, prob))
        if int(h) == origins[0] or pilot:
            rng = np.random.default_rng(np.random.SeedSequence([SEED, int(origin)]))
            draws = rng.choice(sample, 2500)
            for sc in [100, 500, 2500]:
                alg = np.sort(draws[:sc])
                for a in ALPHAS:
                    q, p, feasible = quote(alg, a)
                    exact = quote(sorted_fees, a)
                    convergence.append(
                        (
                            int(origin),
                            a,
                            sc,
                            q,
                            exact[0],
                            p,
                            np.searchsorted(sorted_fees, q, "right") / len(sample),
                        )
                    )
    index = {int(h): i for i, h in enumerate(origins)}
    attempts = attempts.loc[attempts.local.isin(index)]
    for h, marks in attempts.groupby("local"):
        prob = np.searchsorted(np.sort(threshold[index[h]]), marks.tip, side="right") / DONORS
        for row, p in zip(marks.itertuples(), prob, strict=True):
            observed.append(
                (
                    day,
                    int(h + blocks.parent_height.iloc[0]),
                    row.tip,
                    p,
                    row.resolved,
                    bool(row.resolved and h < row.mined <= h + 5),
                )
            )
    suffix = "pilot" if pilot else day
    actions = pd.DataFrame(
        rows, columns=["parent_height", "day", "alpha", "q_wei", "feasible", "p_pred"]
    )
    actions.to_parquet(mode / f"actions_{suffix}.parquet", index=False)
    pd.DataFrame(
        observed,
        columns=["day", "parent_height", "tip_wei", "p_pred", "resolved", "included_within_5"],
    ).to_parquet(mode / f"calibration_{suffix}.parquet", index=False)
    pd.DataFrame(
        convergence,
        columns=[
            "parent_height",
            "alpha",
            "scenarios",
            "mc_q",
            "exact_q",
            "mc_probability",
            "exact_probability_at_mc_q",
        ],
    ).to_csv(mode / f"convergence_{suffix}.csv", index=False)
    digest = hashlib.sha256()
    with raw[0].open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    metadata = dict(
        day=day,
        origins=len(origins),
        transactions=len(tx),
        draws=DONORS,
        seed=SEED,
        sha256_raw=digest.hexdigest(),
        seconds=time.monotonic() - before,
        alphas=ALPHAS,
        max_tip=MAX_TIP,
    )
    (mode / f"run_{suffix}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("day", choices=["2026-07-19", "2026-07-20", "2026-07-21"])
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    run_day(args.day, args.pilot)
