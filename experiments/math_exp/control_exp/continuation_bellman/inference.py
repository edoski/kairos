"""Apply training-frozen state transforms to any contiguous sequence of closed headers."""

import numpy as np

from ..distributional_bellman.tree import next_price
from . import data


def frozen_state(blocks, rows, state):
    """Return (predictors, immediate integer fee) through the last supplied parent.

    Callers verify the freeze manifest once before replay. No realized child header
    or outcome is needed to form the final row, including its integer price.
    """
    rows = np.asarray(rows)
    if state not in data.NAMES:
        raise ValueError(f"Unknown state {state}")
    if (
        rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or not len(rows)
        or rows[0] < 19
        or rows[-1] >= len(blocks)
        or np.any(np.diff(rows) != 1)
    ):
        raise ValueError("Require contiguous parents with 19 earlier context headers")
    context = blocks.block_number.to_numpy()[rows[0] - 19 : rows[-1] + 1]
    if np.any(np.diff(context) != 1):
        raise ValueError("Missing closed block in the requested context")
    base, used, limit = (
        blocks[c].to_numpy()[rows] for c in ("base_fee_per_gas", "gas_used", "gas_limit")
    )
    b = next_price(base, used, limit)
    if state in ("minimal", "prototype"):
        x = np.empty((len(rows), len(data.NAMES[state])), dtype="f4")
        x[:, 0] = b / 1e9
        x[:, 1] = np.log(b / 1e9)
        x[:, 2] = 2 * (used / limit)
        if state == "prototype":
            from ..distributional_bellman.research_data import encoder_fit
            from ..distributional_bellman.sequential import signals

            x[:, 3:5] = signals(blocks, rows, encoder_fit())
    else:
        x = np.empty((len(rows), len(data.ENRICHED)), dtype="f4")
        x[:, 0] = b / 1e9
        data.fill_history(x, blocks, rows)
        with np.load(data.CACHE / "training/signal_full_training.npz") as learned:
            data.apply_signals(x, learned["weights"], 0, len(x))
        x = x[:, : len(data.NAMES[state])]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite decision state")
    return x, b


def audit_validation():
    """Re-form all five state matrices after withholding the last realized child."""
    import torch

    torch.set_num_threads(2)
    blocks = data.read_blocks("validation")
    origins = data.paper_origins(blocks, "validation")
    rows = np.arange(origins[0], origins[-1] + 5)
    discrepancy = {}
    for state in data.NAMES:
        x, b = frozen_state(blocks.iloc[:-1], rows, state)
        cached, immediate, _, _ = data.load_role("validation", state)
        np.testing.assert_array_equal(b, immediate)
        np.testing.assert_array_equal(x, cached)
        discrepancy[state] = float(np.max(np.abs(x - cached)))
    return dict(parents=len(rows), max_abs_discrepancy=discrepancy)


if __name__ == "__main__":
    import json

    print(json.dumps(audit_validation(), indent=2))
