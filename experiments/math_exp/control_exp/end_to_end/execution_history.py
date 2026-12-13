"""Five-block check on factual, fixed-tip observed hashes, with unresolved outcomes bounded."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .execution import OUT, load_environment


def check(repo):
    repo = Path(repo)
    out = repo / OUT
    env = load_environment(repo)
    labels = pd.read_parquet(
        out / "observed_one_step.parquet", filters=[("split", "in", ["validation", "test"])]
    )
    rows = []
    for day, group in labels.groupby("day"):
        # A sufficient predictable bound ensures that the own fee cap cannot bind in K=5.
        group = group.copy()
        idx = group.parent_height.to_numpy() - env.first
        base_bound = env.base[idx + 1].copy()
        # Ethereum gas limit >= 5000; an odd limit permits target+1 excess gas.
        for _ in range(4):
            base_bound = base_bound + np.maximum(base_bound * 2501 // 20_000, 1)
        group = group[group.fee_cap >= base_bound + group.q_wei].copy()
        # The sample includes only episodes with five outcomes available in this UTC day.
        h = group.parent_height.to_numpy()
        end = int((pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=1)).timestamp())
        inside = h + 5 < env.first + len(env.time)
        if inside.any():
            inside[inside] &= env.time[h[inside] + 5 - env.first] < end * 1000
        group = group.loc[inside].copy()
        keys = set(group.tx_hash)
        raw = repo / "outputs/control_exp"
        folder = raw / "mempool_pilot" / day if day == "2026-07-19" else raw / "phase7_6/days" / day
        inclusions = {}
        with ZipFile(folder / (day + ".csv.zip")) as z:
            with z.open(z.namelist()[0]) as stream:
                for chunk in pd.read_csv(
                    stream,
                    usecols=["hash", "included_at_block_height", "included_block_timestamp_ms"],
                    chunksize=100_000,
                ):
                    subset = chunk[chunk.hash.isin(keys)].dropna()
                    # Height zero is an unresolved outcome in the archive. Keep only
                    # explicit inclusions aligned with headers in the permitted corpus slice.
                    subset = subset[
                        subset.included_at_block_height.between(
                            env.first, env.first + len(env.time) - 1
                        )
                    ]
                    ix = subset.included_at_block_height.astype(int).to_numpy() - env.first
                    aligned = subset.included_block_timestamp_ms == env.time[ix] - 1000
                    subset = subset.loc[aligned]
                    inclusions.update(
                        zip(subset.hash, subset.included_at_block_height.astype(int), strict=True)
                    )
        h = group.parent_height.to_numpy()
        q = group.q_wei.to_numpy()
        reported = group.tx_hash.map(inclusions)
        if (
            (reported <= h).any()
            or ((reported == h + 1) & ~group.y.astype(bool)).any()
            or (reported.notna() & (reported != h + 1) & group.y.eq(1)).any()
            or (reported.notna() & group.other_nonce_included).any()
        ):
            raise ValueError("Source inclusion contradicts first-block evidence")
        y = pd.Series(np.nan, index=group.index)
        y.loc[reported.notna()] = (reported[reported.notna()] <= h[reported.notna()] + 5).astype(
            int
        )
        y.loc[group.other_nonce_included] = 0
        y.loc[group.y.eq(1)] = 1
        p, support = env.hazards(h, np.tile(q[:, None], (1, 5)), initial_age_ms=group.age_ms)
        group["known_five_block_inclusion"] = y
        observed_height = reported.copy()
        observed_height.loc[group.y.eq(1)] = h[group.y.eq(1)] + 1
        included = y.eq(1)
        group["observed_include_step"] = (observed_height - h).where(included)
        group["observed_base_wei_if_included"] = np.nan
        group.loc[included, "observed_base_wei_if_included"] = env.base[
            observed_height[included].astype(int).to_numpy() - env.first
        ]
        group["observed_priority_wei_if_included"] = group.q_wei.where(included)
        group["p_five_block"] = 1 - np.prod(1 - p, axis=1)
        group["shared_rank_five_block"] = p.max(axis=1)
        group["all_supported"] = support.all(axis=1)
        rows.append(group)
    all_rows = pd.concat(rows, ignore_index=True)
    official = pd.read_parquet(
        out.parent / "cohort/episodes.parquet", columns=["parent_height", "split"]
    )
    common = set(official.loc[official.split.isin(["validation", "test"]), "parent_height"])
    all_rows["common_economic_origin"] = all_rows.parent_height.isin(common)
    all_rows.to_parquet(out / "observed_five_step.parquet", index=False)
    summaries = []
    for keys, part in all_rows.groupby(["split", "day"]):
        for subset, slab in (
            ("all", part),
            ("age_lt_12s", part[part.age_ms < 12_000]),
            ("common_origin", part[part.common_economic_origin]),
        ):
            y = slab.known_five_block_inclusion
            known = y.notna()
            summaries.append(
                dict(
                    split=keys[0],
                    day=keys[1],
                    population=subset,
                    rows=len(slab),
                    parents=slab.parent_height.nunique(),
                    hashes=slab.tx_hash.nunique(),
                    known_included=int(y.sum()),
                    known_failed=int(y.eq(0).sum()),
                    unknown=int((~known).sum()),
                    factual_lower=y.fillna(0).mean(),
                    factual_upper=y.fillna(1).mean(),
                    predicted=slab.p_five_block.mean(),
                    predicted_shared_rank=slab.shared_rank_five_block.mean(),
                    known_only_brier=((slab.p_five_block[known] - y[known]) ** 2).mean(),
                    support=slab.all_supported.mean(),
                )
            )
    pd.DataFrame(summaries).to_csv(out / "calibration_observed_five_step.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    check(parser.parse_args().root)
