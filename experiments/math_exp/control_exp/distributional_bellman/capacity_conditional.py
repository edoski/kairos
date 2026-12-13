"""A second donor mixture within each prototype, stratified by observable recent volatility."""

import argparse
import time

import numpy as np
import pandas as pd

from ..paper_ml_features import future_fullness
from ..paper_ml_paths import fee_paths
from ..paper_timing_cohort import load_paper_blocks, paper_origins
from ..paper_timing_ml import write_json
from .capacity import OUTPUT, ROOT, donor_labels, load_fit, peak_rss_bytes, predict
from .capacity_validation import diagnostics, scores
from .tree import PrefixTree, build_tree, evaluate_tree

PSEUDOCOUNT = 64


def volatility(blocks, rows):
    start, stop = rows.min() - 19, rows.max() + 1
    frame = blocks.iloc[start:stop]
    full = 2.0 * frame.gas_used.to_numpy() / frame.gas_limit.to_numpy()
    windows = np.lib.stride_tricks.sliding_window_view(full, 20)
    return windows.std(axis=1)[rows - rows.min()]


def conditional_bank(blocks, fit):
    training = paper_origins(blocks, "training")
    vol = volatility(blocks, training)
    edges = np.quantile(vol, [0.25, 0.5, 0.75])
    strata = np.searchsorted(edges, vol, side="right")
    labels = donor_labels(blocks, fit) * 4 + strata
    counts = np.bincount(labels, minlength=4 * len(fit["centers"])).reshape(-1, 4)
    if np.any(counts == 0):
        raise ValueError("Missing volatility stratum for a prototype")
    return labels, counts, edges


def _stratum_mix(counts, g):
    shrink = PSEUDOCOUNT / (counts[:, g] + PSEUDOCOUNT)
    mix = shrink[:, None] * (counts / counts.sum(axis=1, keepdims=True))
    mix[:, g] += 1 - shrink
    return mix


def conditional_weights(prior, counts, stratum):
    """Mix the local and pooled donor laws; an origin's stratum uses only its closed history."""
    p = np.empty((len(prior), counts.size))
    for g in range(4):
        idx = np.flatnonzero(stratum == g)
        local = _stratum_mix(counts, g)
        p[idx] = (prior[idx, :, None] * local).reshape(len(idx), counts.size)
    return p


def run(blocks, rows, fit, bins, partition, *, audit=False):
    start = time.monotonic()
    labels, counts, edges = conditional_bank(blocks, fit)
    strata = np.searchsorted(edges, volatility(blocks, rows), side="right")
    prior = predict(blocks, rows, fit)
    k = prior.shape[1]
    if audit:
        prefix = f"capacity_vol_K{k}"
        p = conditional_weights(prior, counts, strata)
        train = paper_origins(blocks, "training")
        forecasts, cov = diagnostics(
            future_fullness(blocks, train), labels, p, future_fullness(blocks, rows)
        )
        forecasts.to_csv(OUTPUT / f"{prefix}_forecast.csv", index=False)
        cov.to_csv(OUTPUT / f"{prefix}_dependence.csv", index=False)
        write_json(
            OUTPUT / f"{prefix}_donors.json",
            dict(
                k=k,
                pseudocount=PSEUDOCOUNT,
                volatility_edges=edges.tolist(),
                counts=counts.tolist(),
                target="population standard deviation of closed h-19..h fullness",
            ),
        )
        del p
    t0 = time.monotonic()
    tree = build_tree(blocks, labels, bins, partition)
    output = []
    # Within one volatility stratum the empirical-Bayes mixing weights are common to all origins.
    # Collapse the four bank slices exactly before multiplying by the row-specific network prior.
    for g in range(4):
        idx = np.flatnonzero(strata == g)
        if not len(idx):
            continue
        mix = _stratum_mix(counts, g)
        bank = PrefixTree(
            tree.edges,
            [level.reshape(k, 4, -1).sum(axis=1) for level in tree.counts],
            [np.einsum("kg,kgv->kv", mix, level.reshape(k, 4, -1)) for level in tree.increments],
            [np.einsum("kg,kgv->kv", mix, level.reshape(k, 4, -1)) for level in tree.enter_mass],
            tree.routes,
        )
        part = evaluate_tree(blocks, rows[idx], prior[idx], bank)
        part.index = idx
        output.append(part)
    result = pd.concat(output).sort_index()
    if audit:
        result.insert(0, "parent_height", blocks.block_number.to_numpy()[rows])
        file_prefix = f"{prefix}_B{bins}_{partition}"
        result.to_parquet(OUTPUT / f"{file_prefix}_validation.parquet", index=False)
        summary = dict(
            k=k,
            bins=bins,
            partition=partition,
            **scores(fee_paths(blocks, rows), result),
            build_and_solve_seconds=time.monotonic() - t0,
            elapsed_seconds=time.monotonic() - start,
            max_rss_bytes=peak_rss_bytes(),
            fallbacks=(result.fallback_depth > 0).sum(),
        )
        pd.DataFrame([summary]).to_csv(OUTPUT / f"{file_prefix}_scores.csv", index=False)
        print(summary, flush=True)
    return result


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters", type=int, default=64)
    parser.add_argument("--bins", type=int, default=8)
    parser.add_argument("--partition", choices=["uniform", "quantile"], default="uniform")
    cfg = parser.parse_args()
    torch.set_num_threads(2)
    blocks = load_paper_blocks(ROOT)
    run(
        blocks,
        paper_origins(blocks, "validation"),
        load_fit(cfg.clusters),
        cfg.bins,
        cfg.partition,
        audit=True,
    )
