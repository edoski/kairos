import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.paper_timing_cohort import PAPER_WINDOWS, paper_origins


def test_published_origin_counts_and_purges():
    counts = [last - first + 1 for first, last in PAPER_WINDOWS.values()]
    assert counts == [1_182_065, 150_405, 321_066]
    assert PAPER_WINDOWS["validation"][0] - PAPER_WINDOWS["training"][1] - 1 == 200
    assert PAPER_WINDOWS["testing"][0] - PAPER_WINDOWS["validation"][1] - 1 == 200


def test_every_testing_origin_has_history_and_five_outcomes():
    first, last = PAPER_WINDOWS["testing"]
    blocks = pd.DataFrame({"block_number": np.arange(first - 20, last + 6)})
    origins = paper_origins(blocks, "testing")
    assert origins[0] == 20
    assert len(origins) == 321_066
    assert blocks.block_number.iloc[origins[-1] + 5] == last + 5
    for incomplete in [blocks.iloc[1:], blocks.iloc[:-1], blocks.drop(index=100)]:
        with pytest.raises(ValueError):
            paper_origins(incomplete, "testing")
