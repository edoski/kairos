"""Rebuild the two references, freeze the actions and test scaled quotes offline."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..end_to_end.study import held_quotes
from ..penalty_frontier import experiment as ex
from ..penalty_frontier.verify import verify

SRC = ex.HERE / "results"
Q = ex.versions.Q
K = [0, 25, 50, 75, 100, 125, 150]


def scaled(submit, raw, pct, cap):
    # Integer quotes are mandatory. Extend the ramps' nearest-even convention.
    assert pct in K and (raw >= 0).all() and raw.max() * 1.5 < 2**53
    whole = np.rint(raw * (pct / 100)).astype(np.int64)
    return held_quotes(submit, whole, cap), whole


def delayed(q):
    visible = q.copy()
    visible[:, 1:] = np.where(q[:, :-1] >= 0, q[:, :-1], q[:, 1:])
    return visible


def fixtures():
    submit = np.array([3, 5, 1, 2])
    raw = np.array([5, 7, 0, 28])
    q, uncut = scaled(submit, raw, 50, 9.5)
    np.testing.assert_array_equal(uncut, [2, 4, 0, 14])
    np.testing.assert_array_equal(q[:, -1], [2, 4, 0, 9])
    np.testing.assert_array_equal(delayed(q), q)
    np.testing.assert_array_equal(delayed(np.array([[-1, 0, 2, 5, 5]])), [[-1, 0, 0, 2, 5]])
    zero, _ = scaled(submit, raw, 0, 9)
    np.testing.assert_array_equal(zero >= 0, q >= 0)
    np.testing.assert_array_equal(zero[:, -1], 0)
    print("PASS fixture: wait, zero, tick, limit, delay")


def reproduce(dest):
    verify(SRC, True)
    fixtures()
    x = ex.Experiment()
    frames, checks = x.reproduce()
    archive = pd.read_parquet(SRC / "percorsi.parquet")
    np.testing.assert_array_equal(archive[ex.KEY], frames["base"][ex.KEY])
    np.testing.assert_array_equal(np.stack(archive.M4), frames["base"][Q])
    pd.DataFrame(checks).to_csv(dest / "replica.csv", index=False)
    for name in ("base", ex.ROLL):
        frames[name].assign(band=x.bands + 1).to_parquet(dest / (name + ".parquet"), index=False)
    audit = dict(cuts_wei=x.model["price_cuts"].tolist(), M4=x.m4, menu=x.menu.tolist())
    folder = ex.ARCHIVE.parent / "end_to_end/cohort"
    audit["rolling"] = ex.features._rolling_audit(
        x.blocks.reset_index(), pd.read_parquet(folder / "episodes.parquet"), folder
    )
    (dest / "audit.json").write_text(json.dumps(audit, indent=2))
    print("PASS replica and rolling prefixes", audit["cuts_wei"])


def quote(origins, blocks, plan):
    submit = (plan >= 0).argmax(axis=1) + 1
    parent = origins + submit - 1
    seen = blocks.loc[parent]
    assert (seen.timestamp * 1000 + 1000 == seen.cutoff_ms).all()
    assert (seen.cutoff_ms.to_numpy() < blocks.loc[parent + 1].timestamp.to_numpy() * 1000).all()
    raw = seen.all_tx_gas_weighted_p50_wei.to_numpy()
    np.testing.assert_array_equal(scaled(submit, raw, 100, ex.replay.penalty_wei())[0], plan)
    return submit, raw


def pilot(dest):
    origins, common, blocks = ex.replay.load_cohort("validation", pilot=True)
    m = ex.replay.penalty_wei()
    ref = ex.replay.baseline_plans(origins, blocks, m)[ex.ROLL]
    submit, raw = quote(origins, blocks, ref)
    rows = []
    for key, env in ex.replay.load_evaluators().items():
        for pct in K:
            plan, _ = scaled(submit, raw, pct, m)
            np.testing.assert_array_equal(plan >= 0, ref >= 0)
            frame = ex.replay.score(env, origins, common, blocks, plan, m, "pilot")
            np.testing.assert_array_equal(frame.submit_step, submit)
            rows.append(dict(evaluator=key, pct=pct, **ex.summary(frame)))
    pd.DataFrame(rows).to_csv(dest / "pilot.csv", index=False)
    print("PASS pilot 19 July", len(rows), "x", len(origins))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if not (out / "audit.json").exists():
        reproduce(out)
    pilot(out)
