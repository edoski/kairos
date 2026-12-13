"""Validation-only ablations for the frozen network and historical donor library."""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix

from ..paper_ml_features import future_fullness
from ..paper_ml_paths import fee_paths
from ..paper_timing_cohort import load_paper_blocks, paper_origins
from ..paper_timing_metrics import _outcomes
from .capacity import OUTPUT, ROOT, donor_labels, load_fit, peak_rss_bytes, predict
from .tree import build_tree, evaluate_tree


def metrics(fees, result):
    offsets = result.offset.to_numpy()
    truth, paid, savings, relative_regret = _outcomes(fees, offsets)
    return dict(
        n=len(fees),
        cost_wei=paid.mean(),
        savings_pct=100 * savings.mean(),
        accuracy_pct=100 * (offsets == truth + 1).mean(),
        regret_wei=(paid - fees.min(axis=1)).mean(),
        over_optimum_pct=100 * relative_regret.mean(),
        expected_wei=result.expected_wei.mean(),
        fallback_pct=100 * (result.fallback_depth > 0).mean(),
        **{f"offset_{i}_pct": 100 * (offsets == i).mean() for i in range(1, 6)},
    )


def support_diagnostics(blocks, rows, prior, labels, tree):
    """All prefixes on a fixed systematic validation panel, regardless of stopping."""
    training = future_fullness(blocks, paper_origins(blocks, "training"))
    actual = future_fullness(blocks, rows)
    train_bin = np.searchsorted(tree.edges, training, side="right")
    observed = np.searchsorted(tree.edges, actual, side="right")
    group = np.zeros(len(labels), dtype=np.int32)
    node = np.zeros(len(rows), dtype=np.int32)
    donor_weight = prior / np.bincount(labels)
    bins = tree.bins
    records = []
    for depth in range(4):
        counts = tree.counts[depth][:, node].T
        total = (donor_weight * counts).sum(axis=1)
        squared = ((donor_weight**2) * counts).sum(axis=1)
        valid = total > 0
        effective = total[valid] ** 2 / squared[valid]
        train_digit, observed_digit = train_bin[:, depth], observed[:, depth]
        if tree.routes and depth < 3:
            train_digit = tree.routes[depth][group, train_digit]
            observed_digit = tree.routes[depth][node, observed_digit]
        group = group * bins + train_digit
        new_counts = csr_matrix(
            (np.ones(len(labels), dtype=np.int32), (group, labels)),
            shape=(bins ** (depth + 1), len(prior[0])),
        )
        # Materialize only the children of prefixes seen on the small validation panel.
        child_codes = (node[:, None] * bins + np.arange(bins)).ravel()
        children = new_counts[child_codes].toarray().reshape(len(rows), bins, -1)
        mass = np.einsum("rc,rbc->rb", donor_weight, children)
        forecast = mass[valid] / total[valid, None]
        outcomes = observed_digit[valid]
        one_hot = np.eye(bins)[outcomes]
        prob = forecast[np.arange(len(outcomes)), outcomes]
        records.append(
            dict(
                depth=depth,
                panel=len(rows),
                occupied_nodes=(tree.counts[depth].sum(axis=0) > 0).sum(),
                possible_nodes=bins**depth,
                min_donors=int(counts.sum(axis=1).min()),
                uncovered_prefix_pct=100 * (~valid).mean(),
                ess_p01=np.quantile(effective, 0.01),
                ess_median=np.median(effective),
                ess_lt_10_pct=100 * (effective < 10).mean(),
                next_zero_probability_pct=100 * (prob == 0).mean(),
                brier=np.mean(np.sum((forecast - one_hot) ** 2, axis=1)),
                marginal_calibration_tv=0.5 * np.abs(forecast.mean(0) - one_hot.mean(0)).sum(),
            )
        )
        node = node * bins + observed_digit
    return records


def run_resolution(blocks, rows, labels, prior):
    fees = fee_paths(blocks, rows)
    sample = np.arange(0, len(rows), 97)
    records, support = [], []
    archive = pd.read_parquet(
        OUTPUT.parent / "paper_stopping/ml_validation.parquet",
        columns=["parent_height", "prototype_conditional__bellman__offset"],
    )
    np.testing.assert_array_equal(archive.parent_height, blocks.block_number.to_numpy()[rows])
    archived_levels = pd.read_csv(
        OUTPUT.parent / "paper_stopping/ml_validation_resolution_full.csv"
    )
    last = None
    for partition, bins in [("uniform", b) for b in (4, 8, 16, 32)] + [
        ("quantile", 16),
        ("quantile", 32),
        ("pooled32", 32),
    ]:
        start = time.monotonic()
        tree = build_tree(blocks, labels, bins, partition)
        prep_seconds = time.monotonic() - start
        result = evaluate_tree(blocks, rows, prior, tree)
        elapsed = time.monotonic() - start - prep_seconds
        current = metrics(fees, result)
        if partition == "uniform":
            if bins == 4:
                np.testing.assert_array_equal(archive.iloc[:, 1], result.offset)
            if bins in (4, 8):
                ref = archived_levels.query("law=='prototype_conditional' and policy=='bellman'")
                np.testing.assert_allclose(
                    current["cost_wei"],
                    ref.set_index("bins").loc[bins, "realized_wei"],
                    rtol=0,
                    atol=0.00001,
                )
            if last is not None:
                if np.any(result.expected_wei.to_numpy() > last + 1e-4):
                    raise ArithmeticError("Information refinement increased expected optimal cost")
            last = result.expected_wei.to_numpy()
        desc = dict(partition=partition, bins=bins, effective_bins=tree.bins)
        records.append(
            dict(
                **desc,
                **current,
                prepare_seconds=prep_seconds,
                seconds=elapsed,
                process_max_rss_bytes=peak_rss_bytes(),
            )
        )
        result.insert(0, "parent_height", blocks.block_number.to_numpy()[rows])
        result.to_parquet(OUTPUT / f"resolution_{partition}_{bins}_validation.parquet", index=False)
        support.extend(
            dict(**desc, **rec)
            for rec in support_diagnostics(blocks, rows[sample], prior[sample], labels, tree)
        )
        pd.DataFrame(records).to_csv(OUTPUT / "resolution_validation.csv", index=False)
        pd.DataFrame(support).to_csv(OUTPUT / "resolution_support_validation.csv", index=False)
        print(partition, bins, records[-1], flush=True)


def write_contrasts(blocks, rows):
    from ..stopping_metrics import _draw_counts

    days, group = np.unique(blocks.timestamp.to_numpy()[rows] // 86400, return_inverse=True)
    daily_n = np.bincount(group)
    fees = fee_paths(blocks, rows)
    records = []
    for low, high in ((4, 8), (8, 16), (16, 32)):
        offsets = []
        for b in (low, high):
            df = pd.read_parquet(OUTPUT / f"resolution_uniform_{b}_validation.parquet")
            np.testing.assert_array_equal(df.parent_height, blocks.block_number.to_numpy()[rows])
            offsets.append(df.offset.to_numpy() - 1)
        ref, chosen = offsets
        delta = fees[np.arange(len(rows)), chosen] - fees[np.arange(len(rows)), ref]
        totals = np.bincount(group, weights=delta)
        for span in (1, 3):
            draws = _draw_counts(len(days), span, 5000, 2026)
            a, z = np.quantile((draws @ totals) / (draws @ daily_n), [0.025, 0.975])
            records.append(
                dict(
                    bins=high,
                    reference=low,
                    days=len(days),
                    span=span,
                    n=len(rows),
                    delta_wei=delta.mean(),
                    lower_wei=a,
                    upper_wei=z,
                    changed_offset_pct=100 * np.mean(ref != chosen),
                    days_lower=(totals < 0).sum(),
                )
            )
    pd.DataFrame(records).to_csv(OUTPUT / "resolution_paired_validation.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["resolution", "mc", "contrasts"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    blocks = load_paper_blocks(ROOT)
    rows = paper_origins(blocks, "validation")
    if args.stage == "contrasts":
        write_contrasts(blocks, rows)
        return
    fit = load_fit(32)
    labels = donor_labels(blocks, fit)
    prior = predict(blocks, rows, fit)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    if args.stage == "resolution":
        run_resolution(blocks, rows, labels, prior)
        write_contrasts(blocks, rows)
    else:
        from .tree_mc import run_mc

        run_mc(blocks, rows, labels, prior)


if __name__ == "__main__":
    main()
