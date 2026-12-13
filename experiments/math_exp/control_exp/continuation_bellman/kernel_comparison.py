"""Policy-independent one-step validation forecast shared by both Bellman estimators."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ..distributional_bellman.research_kernel import encode
from ..distributional_bellman.sequential import states
from ..paper_timing_cohort import PAPER_WINDOWS
from ..paper_timing_ml import digest
from ..paper_timing_policy import _next_fee
from ..stopping_metrics import _draw_counts


def exact_one_step(kernel, source, price):
    """E[B' | source, B] using the kernel's integer fee update at every mark."""
    mass = kernel["prob"].sum(axis=2)
    gas = kernel["used"].astype(np.int64)
    limit = kernel["limit"].astype(np.int64)
    output = np.empty(len(source))
    for start in range(0, len(source), 8192):
        part = slice(start, start + 8192)
        b = price[part, None]
        if int(b.max()) * int(limit.max()) > np.iinfo(np.int64).max:
            b = b.astype(object)
        child = np.asarray(_next_fee(b, gas, limit), dtype=np.float64)
        output[part] = np.einsum("ij,ij->i", mass[source[part]], child)
    return output


def compare_validation_q2(heights, timestamps, fees, candidate_q2):
    """All matched validation parents forced to opportunity four, irrespective of stopping."""
    first, last = PAPER_WINDOWS["validation"]
    np.testing.assert_array_equal(heights, np.arange(first, last + 1))
    root = Path(__file__).resolve().parents[4]
    base = root / "outputs/control_exp"
    previous = base / "distributional_refinement"
    checksums = json.loads((previous / "selection.json").read_text())["sha256"]

    def checked(path):
        if digest(path) != checksums[str(path.relative_to(root))]:
            raise ValueError(f"Changed frozen comparator input: {path.name}")
        return path

    signals = np.load(checked(previous / "features_original_validation.npy"), mmap_mode="r")[3:]
    if signals.shape != (len(heights), 8) or np.asarray(fees).shape != (len(heights), 5):
        raise ValueError("Mismatched validation cohort")
    if np.asarray(candidate_q2).shape != (len(heights),) or not np.isfinite(candidate_q2).all():
        raise ValueError("Expected one finite Q2 per origin")
    predictions = {"continuation": candidate_q2}
    for name, path in (
        ("sequential32", base / "distributional_bellman/combination_64_price.pkl"),
        ("refined64", previous / "winner.pkl"),
    ):
        with checked(path).open("rb") as stream:
            model = pickle.load(stream)
        # Both published kernels retain the price group of the episode's original parent.
        band = np.searchsorted(model["price_cuts"], fees[:, 0])
        predicted = np.empty(len(band))
        for i, kernel in enumerate(model["kernels"]):
            in_band = band == i
            x = signals[in_band]
            source = (
                encode(x, kernel["partition"])
                if "partition" in kernel
                else states(x, kernel["cuts1"], kernel["cuts2"])
            )
            predicted[in_band] = exact_one_step(kernel, source, fees[in_band, 3])
        predictions[name] = predicted
    target = fees[:, 4]
    _, day, n = np.unique(np.asarray(timestamps) // 86400, return_inverse=True, return_counts=True)
    records = []
    candidate_error = np.asarray(candidate_q2) - target
    for name, prediction in predictions.items():
        err = np.asarray(prediction) - target
        daily_mse = np.bincount(day, weights=np.square(err))
        daily_candidate_mse = np.bincount(day, weights=np.square(candidate_error))
        for span in (1, 3):
            draws = _draw_counts(len(n), span, 5000, 2026)
            total = draws @ n
            delta = np.sqrt((draws @ daily_candidate_mse) / total) - np.sqrt(
                (draws @ daily_mse) / total
            )
            lo, hi = np.quantile(delta, [0.025, 0.975])
            records.append(
                dict(
                    model=name,
                    n=len(err),
                    k=2,
                    opportunity=4,
                    span_days=span,
                    bias_wei=err.mean(),
                    rmse_wei=np.sqrt(np.mean(err**2)),
                    rmse_bp=np.sqrt(np.mean((1e4 * err / fees[:, 3]) ** 2)),
                    candidate_minus_model_rmse_wei=np.sqrt(np.mean(candidate_error**2))
                    - np.sqrt(np.mean(err**2)),
                    lower_delta_wei=lo,
                    upper_delta_wei=hi,
                )
            )
    return pd.DataFrame(records)
