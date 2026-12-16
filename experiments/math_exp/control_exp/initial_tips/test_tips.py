from itertools import product

import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.initial_tips import match, replay


def test_replay_bounds_against_every_endpoint():
    model, _ = replay.paths("validation", "delay_1", 5)
    lower = model[1] - 0.25
    upper = model[1] + 0.1
    box = replay.envelope(model, lower, upper)
    values = [
        replay.metrics(model, np.where(mask, lower, upper)) for mask in product([0, 1], repeat=5)
    ]
    for name, pair in box.items():
        v = [row[name] for row in values]
        np.testing.assert_allclose(pair, [min(v), max(v)], atol=1e-12)


def test_past_only_no_reuse_no_outcome_selection():
    def event(i, t):
        return dict(
            cutoff_ms=t,
            parent_height=t,
            tx_hash=str(i),
            period=0,
            nonce_status="no_anchor",
            busy=False,
            wide_cap=True,
            age_ms=100,
            log_base=0,
            log_cap=1,
            x=0.4,
            log_pool=5,
            log_p50=4,
            log_nonce=0,
            empty=0,
            self_transfer=0,
            zero_value=0,
            sender=str(i),
            y=float(i % 2),
        )

    pool = pd.DataFrame([event(0, 100), event(1, 201), event(2, 200), event(3, 201)])
    a, b = pool.iloc[:2], pool.iloc[2:]
    result = match.pairs(a, b, "fresh")
    assert result.A_cutoff_ms.tolist() == [100, 201] and result.A_tx_hash.is_unique
    assert match.pairs(a.iloc[1:], b.iloc[:1], "fresh").empty
    flip = match.pairs(a.assign(y=np.nan), b.assign(y=1 - b.y), "fresh")
    assert flip.A_tx_hash.equals(result.A_tx_hash)
    zero = match.estimate(result.iloc[:0], np.arange(4))
    assert np.isnan(zero["adjusted_pp"]) and zero["empty_boot"] == 5000
    censored = match.estimate(flip, np.arange(4))
    assert censored["lower_pp"] == -50 and censored["upper_pp"] == 50
    assert np.isnan(censored["boot_lo_pp"])


def test_no_band_overlap_and_no_clipped_donor():
    f = pd.DataFrame(
        dict(
            age_ms=1000,
            tip_cap=[3191935, 3191935, 10_000_000, 5_000_000],
            effective_tip_wei=[3191934, 3191935, 10_000_000, 5_000_000],
            initial=True,
            same_nonce_hashes=1,
            nonce_status="no_anchor",
            wide_cap=True,
        )
    )
    for width in match.WIDTHS:
        a, b = match.select(f, "fresh", width)
        assert a.index.tolist() == [2] and b.index.tolist() == [1]
