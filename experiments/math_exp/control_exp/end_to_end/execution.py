"""Common observational execution environment for the exploratory July 2026 replay.

Policy decisions are complete survivor paths before the evaluation hazard is read.
Only this evaluator sees child gas used. All money inputs are wei/gas.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression

CORPUS = "e7b17cfb-320d-4e6c-93c1-06dbc24f312d"
OUT = Path("outputs/control_exp/end_to_end/execution")
GAS = 21_000
AGE_EDGES = [12_000, 60_000, 300_000, 1_800_000]
Q_EDGES = [0, 1000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000]
CELL_SHAPE = (5, 2, 2, 8)
SHRINK = 20  # pseudo-observations from the coarser age/price surface
TRAIN_END = pd.Timestamp("2026-07-19", tz="UTC")


def _digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _rows(path):
    with gzip.open(path, "rt") as stream:
        yield from map(json.loads, stream)


def market(repo):
    path = repo / "outputs/zenodo-22094893/datasets" / CORPUS / "blocks.parquet"
    start = int(pd.Timestamp("2026-07-06", tz="UTC").timestamp())
    end = int(pd.Timestamp("2026-07-22", tz="UTC").timestamp())
    data = pd.read_parquet(
        path,
        filters=[("timestamp", ">=", start), ("timestamp", "<", end)],
        columns=["block_number", "timestamp", "base_fee_per_gas", "gas_used", "gas_limit"],
    ).set_index("block_number")
    if len(data) < 6 or not (np.diff(data.index) == 1).all():
        raise ValueError("Incomplete market chronology")
    return data


def _labels(repo, blocks):
    control = repo / "outputs/control_exp"
    records, manifests = [], []
    for day in pd.date_range("2026-07-06", "2026-07-21"):
        name = day.date().isoformat()
        directory = control / "phase7_6/days" / name
        pilot = name == "2026-07-19"
        if pilot:
            directory = control / "mempool_pilot" / name
            manifest = directory / "phase3_labels_full.json"
            verified = json.loads(manifest.read_text())
            if not verified["passed"] or len(verified["verified"]) != 132:
                raise ValueError("Unverified pilot labels")
            label_file = directory / "phase3_labels_full_rows.jsonl.gz"
            labels = {
                (r["parent_height"], r["tx_hash"]): r["outcome_included_next"]
                for r in _rows(label_file)
            }
            targets = set(verified["verified"])
            path = directory / "phase3_pilot/inclusion.jsonl.gz"
        else:
            manifest = directory / "extension_complete.json"
            path = directory / "candidates.jsonl.gz"
            complete = json.loads(manifest.read_text())
            if _digest(path) != complete["sha256"][path.name]:
                raise ValueError("Candidate checksum mismatch")
            targets = set(complete["plan"]["targets"])
        manifests.append(
            {
                "day": name,
                "manifest_sha256": _digest(manifest),
                "candidates_sha256": _digest(path),
                "labels_sha256": _digest(label_file) if pilot else None,
            }
        )
        for row in _rows(path):
            h, target = row["parent_height"], row["outcome_target_height"]
            if pilot and target not in targets:
                continue
            if target != h + 1 or target not in targets:
                raise ValueError("Inconsistent target")
            if pilot:
                y = labels.pop((h, row["tx_hash"]))
            else:
                if not row["outcome_complete_block"]:
                    raise ValueError("Unresolved snapshot")
                y = row["outcome_included_next"]
            if row["tx_type"] != 2 or row["gas"] != GAS or row["tip_cap"] < 0:
                continue
            if row["fee_cap"] < blocks.at[target, "base_fee_per_gas"] + row["tip_cap"]:
                continue
            cutoff = 1000 * (blocks.at[h, "timestamp"] + 1)
            if cutoff - row["observed_ms"] != row["age_ms"] or y not in (0, 1):
                raise ValueError("Timing or label mismatch")
            records.append(
                (
                    name,
                    h,
                    row["tx_hash"],
                    row["sender"] + ":" + str(row["nonce"]),
                    row["age_ms"],
                    row["tip_cap"],
                    row["fee_cap"],
                    y,
                    row["outcome_same_nonce_other_included"],
                )
            )
        if pilot and labels:
            raise ValueError("Missing pilot hashes")
    frame = pd.DataFrame(
        records,
        columns=[
            "day",
            "parent_height",
            "tx_hash",
            "group",
            "age_ms",
            "q_wei",
            "fee_cap",
            "y",
            "other_nonce_included",
        ],
    )
    if frame.duplicated(["parent_height", "tx_hash"]).any():
        raise ValueError("Duplicate label")
    # Keep a nonce group in the first chronological role in which it was observed.
    frame["split"] = np.where(
        frame.day < "2026-07-19", "train", np.where(frame.day < "2026-07-20", "validation", "test")
    )
    first = frame.groupby("group", sort=False).split.transform("first")
    excluded = frame.loc[first != frame.split].groupby("split").size().to_dict()
    return frame.loc[first == frame.split].reset_index(drop=True), manifests, excluded


def _indices(age, q, base, full, median):
    if np.any(np.asarray(age) < 0) or np.any(np.asarray(q) < 0):
        raise ValueError("Negative age or priority")
    return np.broadcast_arrays(
        np.searchsorted(AGE_EDGES, age, side="right"),
        np.asarray(base >= median, dtype=int),
        np.asarray(full >= 1, dtype=int),
        np.searchsorted(Q_EDGES, q),
    )


def _monotone(wins, counts, prior):
    return isotonic_regression(
        (wins + SHRINK * prior) / (counts + SHRINK), weights=counts + SHRINK
    ).x


def fit(train, blocks):
    h = train.parent_height.to_numpy()
    base = blocks.loc[h, "base_fee_per_gas"].to_numpy()
    gas = blocks.loc[h + 1, "gas_used"].to_numpy()
    full = 2 * gas / blocks.loc[h + 1, "gas_limit"].to_numpy()
    median = float(np.median(base))
    ok = gas >= GAS
    if train.y[~ok].sum() or not ok.any():
        raise ValueError("Impossible or missing execution evidence")
    a, b, x, q = _indices(train.age_ms, train.q_wei, base, full, median)
    samples = train.assign(a=a, b=b, x=x, q=q, base=base).loc[ok]
    table = samples.groupby(["a", "b", "x", "q"]).agg(
        n=("y", "size"),
        yes=("y", "sum"),
        parents=("parent_height", "nunique"),
        groups=("group", "nunique"),
        age_min=("age_ms", "min"),
        age_max=("age_ms", "max"),
        q_min=("q_wei", "min"),
        q_max=("q_wei", "max"),
        base_min=("base", "min"),
        base_max=("base", "max"),
    )
    table = table.reindex(
        pd.MultiIndex.from_product([range(n) for n in CELL_SHAPE], names=["a", "b", "x", "q"])
    )
    for col in ["n", "yes", "parents", "groups"]:
        table[col] = table[col].fillna(0).astype(int)
    n = table.n.to_numpy().reshape(CELL_SHAPE)
    yes = table.yes.to_numpy().reshape(CELL_SHAPE)
    prob = np.empty(CELL_SHAPE)
    for age in range(CELL_SHAPE[0]):
        prior = (yes[age].sum() + 0.5) / (n[age].sum() + 1)
        coarse = _monotone(yes[age].sum(axis=(0, 1)), n[age].sum(axis=(0, 1)), prior)
        for price in (0, 1):
            for fullness in (0, 1):
                prob[age, price, fullness] = _monotone(
                    yes[age, price, fullness], n[age, price, fullness], coarse
                )
    table["p"] = prob.ravel()
    return table.reset_index(), median


class ExecutionEnvironment:
    def __init__(self, blocks, table, median):
        self.first = int(blocks.index[0])
        self.base = blocks.base_fee_per_gas.to_numpy()
        self.gas = blocks.gas_used.to_numpy()
        self.full = 2 * self.gas / blocks.gas_limit.to_numpy()
        self.time = blocks.timestamp.to_numpy() * 1000 + 1000
        self.median = median
        table = table.sort_values(["a", "b", "x", "q"])
        self.surface = {
            c: table[c].to_numpy().reshape(CELL_SHAPE)
            for c in [
                "p",
                "parents",
                "groups",
                "age_min",
                "age_max",
                "q_min",
                "q_max",
                "base_min",
                "base_max",
            ]
        }

    def probability(self, parent_height, bid_wei, age_ms):
        """Ex post one-block probability, with strict within-cell empirical support."""
        h, q, age = np.broadcast_arrays(
            np.asarray(parent_height) - self.first, np.asarray(bid_wei), np.asarray(age_ms)
        )
        if (h < 0).any() or (h + 1 >= len(self.gas)).any():
            raise ValueError("Parent outside July cohort")
        base = self.base[h]
        i = _indices(age, q, base, self.full[h + 1], self.median)
        s = self.surface
        physical = self.gas[h + 1] >= GAS
        support = (
            (s["groups"][i] >= 20)
            & (s["parents"][i] >= 5)
            & (age >= s["age_min"][i])
            & (age <= s["age_max"][i])
            & (q >= s["q_min"][i])
            & (q <= s["q_max"][i])
            & (base >= s["base_min"][i])
            & (base <= s["base_max"][i])
        )
        return np.where(physical, s["p"][i], 0), ~physical | support

    def hazards(self, heights, bids_wei, age_reset=False, initial_age_ms=0):
        """N x 5 hazards/support along an alive path. -1 is the only wait symbol."""
        h = np.asarray(heights)
        q = np.asarray(bids_wei)
        if (
            q.shape != (len(h), 5)
            or not np.isfinite(q).all()
            or (q < -1).any()
            or np.any(q != np.floor(q))
            or np.any(np.diff(q, axis=1) < 0)
        ):
            raise ValueError("Invalid bid path or a withdrawn / decreased bid")
        if (h < self.first).any() or (h + 5 >= self.first + len(self.base)).any():
            raise ValueError("Episode extends outside available market")
        ts = self.time[h[:, None] - self.first + np.arange(5)]
        active = q >= 0
        new_hash = active & np.column_stack((np.ones(len(h), bool), ~active[:, :-1]))
        if age_reset:
            new_hash[:, 1:] |= active[:, :-1] & (q[:, 1:] > q[:, :-1])
        latest = np.maximum.accumulate(np.where(new_hash, ts, -1), axis=1)
        init_age = np.broadcast_to(np.asarray(initial_age_ms), (len(h),))[:, None]
        # Historical five-block check sometimes starts with an already-observed hash.
        age = np.where(active, ts - latest + init_age, 0)
        p, support = self.probability(h[:, None] + np.arange(5), np.maximum(q, 0), age)
        return p * active, support & active

    def replay(
        self,
        heights,
        bids_wei,
        M_wei,
        policy,
        seed=20261211,
        mode="exact",
        draws=1,
        age_reset=False,
        shared_rank=False,
    ):
        h = np.asarray(heights, dtype=np.int64)
        q = np.asarray(bids_wei)
        if not np.isfinite(M_wei) or M_wei <= 0 or np.any(q > M_wei):
            raise ValueError("Penalty and bid cap differ from the approved units/constraint")
        p, supported = self.hazards(h, q, age_reset=age_reset)
        active = q >= 0
        # Sensitivity: one latent rank per episode in place of independent attempts.
        if shared_rank:
            cum = np.maximum.accumulate(p, axis=1)
            weights = np.diff(cum, axis=1, prepend=0)
            survival = 1 - np.column_stack((np.zeros(len(h)), cum[:, :-1]))
        else:
            survival = np.cumprod(np.column_stack((np.ones(len(h)), 1 - p[:, :-1])), axis=1)
            weights = survival * p
        tail = np.maximum(0, 1 - weights.sum(axis=1))
        step = np.arange(1, 6)
        price = self.base[h[:, None] - self.first + step] / 1e9
        tips = np.maximum(q, 0) / 1e9
        submit = np.where(active.any(axis=1), active.argmax(axis=1) + 1, np.nan)
        base = pd.DataFrame(
            {
                "origin": h,
                "day": pd.to_datetime(self.time[h - self.first], unit="ms", utc=True).strftime(
                    "%Y-%m-%d"
                ),
                "policy": policy,
                "draw": 0,
                "submit_step": submit,
                "attempt_mass": (survival * active).sum(axis=1),
                "unsupported_attempt_mass": (survival * (active & ~supported)).sum(axis=1),
            }
        )
        if mode == "compact":
            for j in range(5):
                base[f"inc_{j + 1}"] = weights[:, j]
            return base.assign(
                base_paid=(weights * price).sum(axis=1),
                priority_paid=(weights * tips).sum(axis=1),
                penalty=tail * M_wei / 1e9,
            )
        if mode == "exact":
            rows = []
            for j in range(5):
                rows.append(
                    base.assign(
                        include_step=j + 1,
                        base_paid=price[:, j],
                        priority_paid=tips[:, j],
                        penalty=0.0,
                        outcome_weight=weights[:, j],
                    )
                )
            rows.append(
                base.assign(
                    include_step=np.nan,
                    base_paid=0.0,
                    priority_paid=0.0,
                    penalty=M_wei / 1e9,
                    outcome_weight=tail,
                )
            )
            return pd.concat(rows, ignore_index=True).loc[lambda r: r.outcome_weight > 0]
        if mode != "crn" or draws < 1:
            raise ValueError("Unknown estimator or invalid draw count")
        # Indexed by origin, draw, and attempt. Independent of policy, direction or batching.
        u = np.stack(
            [np.random.default_rng([seed, int(parent)]).random((draws, 5)) for parent in h]
        )
        hits = (u[:, :, :1] if shared_rank else u) < p[:, None, :]
        first = hits.argmax(axis=2)
        inc = hits.any(axis=2)
        i = np.arange(len(h))[:, None]
        return (
            base.loc[base.index.repeat(draws)]
            .reset_index(drop=True)
            .assign(
                draw=np.tile(np.arange(draws), len(h)),
                include_step=np.where(inc, first + 1, np.nan).ravel(),
                base_paid=np.where(inc, price[i, first], 0).ravel(),
                priority_paid=np.where(inc, tips[i, first], 0).ravel(),
                penalty=np.where(inc, 0.0, M_wei / 1e9).ravel(),
                outcome_weight=1.0,
            )
        )


def load_environment(repo_root):
    root = Path(repo_root)
    path = root / OUT
    meta = json.loads((path / "configuration.json").read_text())
    return ExecutionEnvironment(
        market(root),
        pd.read_parquet(path / "hazard_surface.parquet"),
        meta["train_base_median_wei"],
    )


def _statistics(frame):
    return pd.Series(
        {
            "rows": len(frame),
            "inclusions": int(frame.y.sum()),
            "predicted": frame.p.mean(),
            "observed": frame.y.mean(),
            "brier": ((frame.y - frame.p) ** 2).mean(),
            "support": frame.support.mean(),
            "logloss": -np.mean(np.log(np.clip(np.where(frame.y, frame.p, 1 - frame.p), 1e-12, 1))),
        }
    )


def build(repo):
    out = repo / OUT
    out.mkdir(parents=True, exist_ok=True)
    blocks = market(repo)
    data, inputs, excluded = _labels(repo, blocks)
    train = data[data.split.eq("train")]
    h = train.parent_height.to_numpy()
    if (
        blocks.loc[h + 1, "timestamp"].max() + 1 >= TRAIN_END.timestamp()
        or data.groupby("group").split.nunique().max() != 1
    ):
        raise ValueError("Split leakage")
    table, median = fit(train, blocks)
    table.to_parquet(out / "hazard_surface.parquet", index=False)
    metadata = dict(
        train="2026-07-06/2026-07-18",
        validation="2026-07-19",
        exploratory_test="2026-07-20/2026-07-21",
        train_base_median_wei=median,
        shrinkage=SHRINK,
        fee_upper_wei=Q_EDGES,
        age_edges_ms=AGE_EDGES,
        min_parents=5,
        min_groups=20,
        splits_removed_group_overlap=excluded,
        chronology="UTC; cutoffs +1s; complete roster h+1",
        reserve="outside scope",
        seed=20261211,
        source_manifests=inputs,
    )
    (out / "configuration.json").write_text(json.dumps(metadata, indent=2) + "\n")
    env = load_environment(repo)
    data["p"], data["support"] = env.probability(data.parent_height, data.q_wei, data.age_ms)
    data["age_band"] = np.searchsorted(AGE_EDGES, data.age_ms, side="right")
    data["tip_band"] = np.searchsorted(Q_EDGES, data.q_wei)
    data["base_high"] = blocks.loc[data.parent_height, "base_fee_per_gas"].to_numpy() >= median
    data["full_child"] = env.full[data.parent_height + 1 - env.first] >= 1
    data["probability_decile"] = np.minimum((10 * data.p).astype(int), 9)
    data.to_parquet(out / "observed_one_step.parquet", index=False)
    for cols in (
        ["split"],
        ["split", "day"],
        ["split", "age_band"],
        ["split", "tip_band"],
        ["split", "base_high", "full_child"],
        ["split", "probability_decile"],
    ):
        data.groupby(cols).apply(_statistics, include_groups=False).to_csv(
            out / ("calibration_" + "_".join(cols) + ".csv")
        )
    origins = pd.read_parquet(
        out.parent / "cohort/episodes.parquet", columns=["split", "parent_height"]
    )
    common = origins[origins.split.isin(["validation", "test"])]
    common_labels = data.merge(common, on=["split", "parent_height"], validate="many_to_one")
    common_labels.groupby("split").apply(_statistics, include_groups=False).to_csv(
        out / "calibration_common_origin.csv"
    )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    build(parser.parse_args().root)
