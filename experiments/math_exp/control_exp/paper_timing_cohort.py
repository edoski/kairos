"""Coorti Ethereum del paper KAIROS. I limiti sono altezze inclusive del parent."""

from pathlib import Path

import numpy as np
import pandas as pd
from blockweaver import open_dataset

from experiments.math_exp.control_exp.mempool_audit import sha256

DATASET_ID = "e7b17cfb-320d-4e6c-93c1-06dbc24f312d"
DATASET_SHA256 = "4a8482552e3730ad68243a042eaa92b112450b36411f11a18947e9682d2e62e0"
# Training e validation: voce Ethereum in experiments/feature_ablation.py, _CHAINS.
# Testing K=5: experiments/held_out.py, K massimo 200; anche experiments/horizon_refinement.py.
PAPER_WINDOWS = {
    "training": (23_936_094, 25_118_158),
    "validation": (25_118_359, 25_268_763),
    "testing": (25_268_964, 25_590_029),
}


def load_paper_blocks(root: Path) -> pd.DataFrame:
    """Carica la copia Zenodo pubblicata; interrompe in caso di identità o contenuto diversi."""
    dataset = open_dataset(root / "outputs" / "zenodo-22094893" / "datasets" / DATASET_ID)
    if str(dataset.dataset_id) != DATASET_ID or dataset.chain_id != 1:
        raise ValueError("Corpus diverso da Ethereum del paper")
    if sha256(dataset.data_path) != DATASET_SHA256:
        raise ValueError("Il contenuto del parquet differisce dal corpus Ethereum del paper")
    return pd.read_parquet(dataset.data_path)


def paper_origins(blocks: pd.DataFrame, role: str) -> np.ndarray:
    """Posizioni iloc per K=5. Servono 20 parent di input, il loro predecessore e 5 esiti."""
    first, last = PAPER_WINDOWS[role]
    heights = blocks.block_number.to_numpy()
    start, stop = np.searchsorted(heights, (first, last + 1))
    if start < 20 or stop + 5 > len(heights):
        raise ValueError(f"{role}: mancano blocchi per la storia o gli esiti")
    if not np.array_equal(heights[start - 20 : stop + 5], np.arange(first - 20, last + 6)):
        raise ValueError(f"{role}: blocchi mancanti, duplicati o disordinati")
    return np.arange(start, stop)


def cohort_audit(blocks: pd.DataFrame) -> pd.DataFrame:
    """Controllo di geometria e date, indipendente dai valori delle fee e dai modelli."""
    records = []
    previous_end = int(blocks.block_number.iloc[0]) - 1
    for role, (first, last) in PAPER_WINDOWS.items():
        origins = paper_origins(blocks, role)
        first_ts, last_ts, last_outcome_ts = pd.to_datetime(
            blocks.timestamp.iloc[[origins[0], origins[-1], origins[-1] + 5]], unit="s", utc=True
        )
        records.append(
            {
                "role": role,
                "first_parent_block": first,
                "last_parent_block": last,
                "origins": len(origins),
                "first_parent_utc": first_ts,
                "last_parent_utc": last_ts,
                "last_outcome_utc": last_outcome_ts,
                "prior_excluded_parents": first - previous_end - 1,
            }
        )
        previous_end = last
    return pd.DataFrame(records)
