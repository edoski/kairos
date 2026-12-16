"""Stop before fitting if the adapter differs on even one survivor decision."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..end_to_end import bellman as b
from ..full_control import features, replay, solver
from .transition import parity_scores

ARCHIVE = Path("outputs/control_exp/full_control")


def archived(origins, split):
    keys = [f"q_{i}" for i in range(1, 6)]
    frame = pd.read_parquet(
        ARCHIVE / split / "origins.parquet",
        filters=[("policy", "==", "activity"), ("evaluator", "==", "history")],
        columns=["origin", *keys],
    )
    assert frame.origin.is_unique
    return frame.set_index("origin").loc[origins, keys].to_numpy()


def check(models):
    h, _, blocks = replay.load_cohort("validation", pilot=True)
    bands, states, fees = features.candidate_states(blocks, h, models)
    args = models["activity"], bands, states["activity"], fees
    reference, tips = solver.scores(*args, 4)
    curve = b.read_config(b.PILOT / "phase7_3/critical_candidate_models.json")["models"][
        "priority_log"
    ]
    actual = parity_scores(*args, tips, replay.penalty_wei(), curve)
    np.testing.assert_allclose(actual, reference, atol=1e-4, rtol=0)
    plan = b.choose_paths(actual, tips)
    np.testing.assert_array_equal(plan, b.choose_paths(reference, tips))
    np.testing.assert_array_equal(plan, archived(h, "validation"))
    return dict(
        n=len(h),
        first=int(h[0]),
        last=int(h[-1]),
        scores=actual.size,
        max_gap_wei=float(abs(actual - reference).max()),
        slots=plan.size,
        changes=0,
    )


if __name__ == "__main__":
    print(json.dumps(check(features.load_models())))


def nonneutral(panel, models, blocks, theta, scores, tips, penalty, curve):
    """Solve explicitly tilted rows, independent of the affine fast path."""
    h = panel.h[:8]
    bands, states, fees = features.candidate_states(blocks, h, models)
    ids = states["activity"]
    actual = np.empty_like(scores[: len(h)])
    for band in np.unique(bands):
        select = np.flatnonzero(bands == band)
        k = models["activity"]["kernels"][band]
        mu = k["prob"]
        n, m, _ = mu.shape
        rows = ids[select].ravel()
        total = n + len(rows)
        full = np.zeros((total, m, total))
        full[:n, :, :n] = mu
        q = mu[rows].copy()
        shift = 2 * np.tanh(panel.weights[select].reshape(-1, 64) @ theta)
        high = 2 * k["used"] >= k["limit"]
        q[:, high] *= np.exp(shift[:, None, None])
        q /= q.sum(axis=(1, 2), keepdims=True)
        np.testing.assert_array_equal(q > 0, mu[rows] > 0)
        full[n:, :, :n] = q
        idx = np.arange(n, total).reshape(-1, 5)
        model = dict(price_cuts=np.array([]), kernels=[dict(k, prob=full)])
        actual[select] = solver.action_scores(
            model, np.zeros(len(idx), int), idx, fees[select], tips, penalty, curve
        )
    np.testing.assert_allclose(actual, scores[: len(h)], rtol=0, atol=1e-4)
    np.testing.assert_array_equal(
        b.choose_paths(actual, tips), b.choose_paths(scores[: len(h)], tips)
    )
    return dict(
        n=len(h),
        scores=actual.size,
        max_gap_wei=float(abs(actual - scores[: len(h)]).max()),
        changes=0,
    )
