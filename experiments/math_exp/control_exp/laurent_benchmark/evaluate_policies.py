"""Re-solve both original Bellman controllers on July headers and certify economic actions."""

import argparse
import hashlib
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ..end_to_end import bellman, study
from .evaluate import OUT


def run(stage):
    torch.set_num_threads(2)
    market = pd.read_parquet(study.OUT / "cohort/blocks.parquet").rename(
        columns={
            "parent_height": "block_number",
            "base_wei": "base_fee_per_gas",
            "all_tx_gas_weighted_p50_wei": "effective_priority_fee_per_gas_p50",
            "all_tx_gas_weighted_p90_wei": "effective_priority_fee_per_gas_p90",
        }
    )
    if set(market.day) - {f"2026-07-{d:02}" for d in range(6, 22)}:
        raise ValueError("Unexpected market days")
    rows = []
    for family in ("ar", "sequential"):
        actions = pd.read_parquet(
            OUT / f"{stage}.parquet",
            filters=[("scenario", "==", "primary"), ("policy", "==", f"bellman_{family}")],
        )
        for sigma, df in actions.groupby("sigma"):
            origins = df.origin.to_numpy()
            offsets = market.block_number.searchsorted(origins)
            np.testing.assert_array_equal(market.block_number.to_numpy()[offsets], origins)
            start = perf_counter()
            scores, tips = bellman.policy_scores(market, offsets, family, penalty_k=sigma)
            path = bellman.choose_paths(scores, tips)
            elapsed = perf_counter() - start
            np.testing.assert_array_equal(df[[f"q_{j}" for j in range(1, 6)]].to_numpy(), path)
            rows.append(
                dict(
                    family=family,
                    sigma=int(sigma),
                    n=len(origins),
                    opportunities=path.size,
                    tip_grid_size=len(tips),
                    first_tip_choices=len(np.unique(path[:, 0])),
                    distinct_paths=len(np.unique(path, axis=0)),
                    elapsed_seconds=elapsed,
                    action_hash=hashlib.sha256(path.astype("<i8").tobytes()).hexdigest(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / f"{stage}_bellman_rebuild.csv", index=False)
    print(f"{stage}: {sum(r['opportunities'] for r in rows)} recomputed Bellman actions matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "validation", "test"])
    run(parser.parse_args().stage)
