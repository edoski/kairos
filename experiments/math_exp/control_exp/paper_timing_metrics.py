"""Confronto del solo timing su Ethereum. Tutti gli offset pubblici partono da 1."""

import numpy as np
import pandas as pd

from kairos.observations import classification_metrics


def rolling_offsets(predictions, origins):
    """Algoritmo 1 a K=5. Ogni vettore usa gli stessi indici dei parent consecutivi."""
    starts = np.asarray(origins)
    if starts.ndim != 1 or starts.size == 0 or starts.dtype.kind not in "iu" or starts.min() < 0:
        raise ValueError("origins must contain nonnegative integer parent indices")
    head = starts.astype(np.int64, copy=True)
    for k in (5, 4, 3, 2):
        actions = np.asarray(predictions[k])
        if actions.ndim != 1 or head.max() >= len(actions):
            raise ValueError(f"missing rolling decision origins at K={k}")
        choices = actions[head]
        if choices.dtype.kind not in "iu" or choices.min() < 1 or choices.max() > k:
            raise ValueError(f"offsets at visited parents must be integers in [1, {k}]")
        head += choices == k
    return (head - starts + 1).astype(np.int8)


def _outcomes(fees, offsets):
    fees, offsets = np.asarray(fees), np.asarray(offsets)
    if fees.ndim != 2 or fees.shape[1] != 5 or not len(fees) or fees.dtype.kind not in "iu":
        raise ValueError("future base fees must be a nonempty integer array of shape (n, 5)")
    if fees.min() < 1:
        raise ValueError("percentage metrics require strictly positive base fees")
    if offsets.shape != (len(fees),) or offsets.dtype.kind not in "iu":
        raise ValueError("expected one integer offset per origin")
    if offsets.min() < 1 or offsets.max() > 5:
        raise ValueError("offsets must lie in [1, 5]")
    # argmin on integer wei preserves the earliest exact minimum, including ties.
    truth = fees.argmin(axis=1)
    rows = np.arange(len(fees))
    selected = fees[rows, offsets - 1].astype(np.float64)
    immediate = fees[:, 0].astype(np.float64)
    minimum = fees[rows, truth].astype(np.float64)
    return truth, selected, (immediate - selected) / immediate, (selected - minimum) / minimum


def timing_metrics(future_base_wei, offsets):
    """Medie su origini. Per le quattro metriche del paper la scala è percentuale."""
    truth, selected, savings, gap = _outcomes(future_base_wei, offsets)
    scores = classification_metrics(np.asarray(offsets, dtype=np.int64) - 1, truth)
    return {
        "accuracy_pct": 100 * scores["accuracy"],
        "macro_f1_pct": 100 * scores["f1_macro"],
        "savings_pct": 100 * savings.mean(),
        "over_optimum_pct": 100 * gap.mean(),
        "selected_gwei": selected.mean() / 1e9,
        "mean_offset": np.mean(offsets),
        "median_savings_pct": 100 * np.median(savings),
    }


def _cluster_class_counts(truth, predicted, groups, count):
    """Conserva i conteggi necessari per ricalcolare macro-F1 in ogni replica."""
    matches = truth == predicted
    total = np.bincount(groups * 5 + truth, minlength=count * 5)
    total += np.bincount(groups * 5 + predicted, minlength=count * 5)
    hits = np.bincount((groups * 5 + truth)[matches], minlength=count * 5)
    return hits.reshape(count, 5), total.reshape(count, 5)


def _macro_f1(weights, counts):
    hits, total = counts
    denom = weights @ total
    valid = denom > 0
    by_class = np.divide(2 * (weights @ hits), denom, out=np.zeros_like(denom), where=valid)
    return by_class.sum(axis=1) / valid.sum(axis=1)


def paired_intervals(future_base_wei, candidate, reference, clusters, *, resamples=2000, seed=2026):
    """IC percentili 95% per candidato meno riferimento, in punti percentuali.

    Per ogni replica si estraggono con reinserimento tanti cluster temporali quanti
    quelli osservati. Lo stesso campione serve a entrambe le politiche. Le medie
    pesano le origini, quindi un cluster parziale pesa quanto i suoi blocchi.
    Il macro-F1 usa le classi presenti nella verità o nelle previsioni, come KAIROS.
    """
    truth, _, savings, gap = _outcomes(future_base_wei, candidate)
    _, _, ref_savings, ref_gap = _outcomes(future_base_wei, reference)
    clusters = np.asarray(clusters)
    if clusters.shape != truth.shape or pd.isna(clusters).any() or resamples < 1:
        raise ValueError("expected one valid cluster per origin and positive resamples")
    labels, groups = np.unique(clusters, return_inverse=True)
    n = len(labels)
    if n < 2:
        raise ValueError("temporal bootstrap requires at least two clusters")
    candidate = np.asarray(candidate, dtype=np.int64) - 1
    reference = np.asarray(reference, dtype=np.int64) - 1
    candidate_counts = _cluster_class_counts(truth, candidate, groups, n)
    ref_counts = _cluster_class_counts(truth, reference, groups, n)
    correct = (candidate == truth).astype(float) - (reference == truth)
    cluster_deltas = np.column_stack(
        [np.bincount(groups, weights=v) for v in (correct, savings - ref_savings, gap - ref_gap)]
    )
    sizes = np.bincount(groups)

    def evaluate(weights):
        means = (weights @ cluster_deltas) / (weights @ sizes)[:, None]
        f1_diff = _macro_f1(weights, candidate_counts) - _macro_f1(weights, ref_counts)
        return 100 * np.column_stack((means[:, 0], f1_diff, means[:, 1:]))

    rng = np.random.default_rng(seed)
    draws = np.empty((resamples, 4))
    for start in range(0, resamples, 128):
        stop = min(start + 128, resamples)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=stop - start).astype(float)
        draws[start:stop] = evaluate(weights)
    lower, upper = np.quantile(draws, (0.025, 0.975), axis=0)
    return pd.DataFrame(
        {
            "metric": ["accuracy_pct", "macro_f1_pct", "savings_pct", "over_optimum_pct"],
            "delta": evaluate(np.ones((1, n)))[0],
            "lower": lower,
            "upper": upper,
        }
    )
