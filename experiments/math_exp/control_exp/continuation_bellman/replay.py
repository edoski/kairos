"""Single historical replay of the frozen validation winner, with archived matched actions."""

import json
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import backward, data, evaluation
from .kernel_comparison import compare_validation_q2
from .study import COUNTS, OUT, atomic_json, economic_score, now, sha, verify


def evaluate_frozen():
    lock = verify()
    if (OUT / "replay.json").exists():
        receipt = json.loads((OUT / "replay.json").read_text())
        if receipt["freeze_sha256"] != sha(OUT / "freeze.json") or any(
            sha(OUT / f) != digest for f, digest in receipt["outputs"].items()
        ):
            raise ValueError("Replay receipt mismatch")
        return
    name = lock["winner"]
    with (OUT / lock["policy_file"]).open("rb") as file:
        policy = pickle.load(file)
    _, btrain, _, _ = data.load_role("training", "minimal")
    cuts = np.quantile(btrain[:-4], [0.25, 0.5, 0.75])
    tail_cuts = np.quantile(btrain[:-4], [0.95, 0.99])
    begin = now()
    evidence = {}
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        work = Path(directory)
        for role in ["validation", "testing"]:
            x, b, heights, times = data.load_role(
                role, lock["config"]["state"], freeze=OUT / "freeze.json"
            )
            origins = np.arange(len(b) - 4)
            if len(origins) != COUNTS[role]:
                raise ValueError("Unexpected role size")
            offsets = backward.replay(policy, x, b, origins)
            q = backward.q_path(policy, x, b, origins)
            fees = np.lib.stride_tricks.sliding_window_view(b, 5)
            frame = data.load_comparators(role, freeze=OUT / "freeze.json")
            np.testing.assert_array_equal(heights[:-4], frame.parent_height)
            np.testing.assert_array_equal(times[:-4], frame.timestamp_utc_s)
            np.testing.assert_array_equal(
                fees, frame[[f"base_plus_{i}_wei" for i in range(1, 6)]].to_numpy()
            )
            if role == "validation":
                np.testing.assert_array_equal(
                    offsets, np.load(OUT / "development" / name / "offset_validation.npy")
                )
                if economic_score(b, origins, offsets) != lock["validation"]:
                    raise ValueError("Frozen checkpoint failed to reproduce selection")
                compare_validation_q2(heights[:-4], times[:-4], fees, q[:, 3]).to_csv(
                    work / "validation_q2_kernels.csv", index=False
                )
            frame["continuation"] = offsets
            for j in range(4):
                frame[f"q{5 - j}_step{j + 1}_wei"] = q[:, j]
            frame["expected_wei"] = np.minimum(b[:-4], q[:, 0])
            frame.to_parquet(work / f"decisions_{role}.parquet", index=False)
            rules = {
                key: frame[key].to_numpy()
                for key in ["continuation", "sequential32", "refined64", "kairos"]
            }
            # Older receipts authenticate the ex ante values for both frozen solvers.
            old = pd.read_parquet(
                data.REFINEMENT / f"decisions_{role}.parquet",
                columns=["parent_height", "expected_wei", "previous_expected_wei"],
            )
            np.testing.assert_array_equal(old.parent_height, frame.parent_height)
            values = {
                "continuation": frame.expected_wei.to_numpy(),
                "refined64": old.expected_wei.to_numpy(),
                "sequential32": old.previous_expected_wei.to_numpy(),
            }
            tables = evaluation.evaluate(
                fees,
                times[:-4],
                rules,
                cuts,
                candidate="continuation",
                expected=values,
                tail_cuts=tail_cuts,
            )
            tables["continuation"] = evaluation.continuation_diagnostics(
                fees, q, cuts, offsets=offsets
            )
            for key, table in tables.items():
                table.to_csv(work / f"{key}_{role}.csv", index=False)
            if role == "testing":
                scores = tables["scores"].set_index("law")
                for rule, cost, accuracy in [
                    ("kairos", 175.830759, 42.471),
                    ("sequential32", 175.846203, 43.624),
                    ("refined64", 175.845998, 43.601),
                ]:
                    if (
                        abs(scores.loc[rule, "selected_wei"] / 1e6 - cost) > 0.00000051
                        or abs(scores.loc[rule, "accuracy_pct"] - accuracy) > 0.00051
                    ):
                        raise ValueError(f"Archived baseline failed to reproduce: {rule}")
            evidence[role] = dict(
                n=len(origins),
                first=int(heights[0]),
                last=int(heights[-5]),
                comparator_sha256=sha(data.REFINEMENT / f"decisions_{role}.parquet"),
                source_sha256=sha(data.REFINEMENT / f"replay_{role}.json"),
            )
        hashes = {p.name: sha(p) for p in work.iterdir()}
        for path in work.iterdir():
            os.replace(path, OUT / path.name)
    atomic_json(
        OUT / "replay.json",
        dict(
            winner=name,
            started_utc=begin,
            completed_utc=now(),
            freeze_sha256=sha(OUT / "freeze.json"),
            price_cuts_train_wei=cuts.tolist(),
            price_tail_cuts_wei=tail_cuts.tolist(),
            inputs=evidence,
            outputs=hashes,
            git_head=json.loads((OUT / "preregistration.json").read_text())["git_head"],
        ),
    )
