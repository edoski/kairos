import numpy as np
import pandas as pd
import pytest

from experiments.math_exp.control_exp.distributional_bellman.study import (
    END,
    START,
    prospective_rows,
)


def test_prospective_utc_coverage_and_context():
    # Deliberately coarse synthetic time steps; the source verifies canonicality independently.
    ts = np.arange(int(START.timestamp()) - 21 * 3600, int(END.timestamp()) + 6 * 3600, 3600)
    blocks = pd.DataFrame(dict(timestamp=ts, block_number=np.arange(len(ts)) + 100))
    rows = prospective_rows(blocks)
    assert ts[rows[0]] == START.timestamp()
    assert ts[rows[-1]] == END.timestamp() - 3600
    for damaged in (blocks.iloc[3:], blocks.iloc[:-3], blocks.drop(33)):
        with pytest.raises(ValueError):
            prospective_rows(damaged)
