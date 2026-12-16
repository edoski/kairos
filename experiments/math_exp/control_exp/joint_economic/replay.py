"""Offline pricing on the frozen July landmark survival surface."""

from functools import cache

import numpy as np
import pandas as pd

from ..e2e_validation import economics, survival
from ..full_control import replay as historical
from ..full_control.study import checked
from ..version_validation import replay as versions


@cache
def _market():
    folder = historical.OLD / "cohort"
    fields = [
        "parent_height",
        "day",
        "split",
        "warmup_complete",
        "timestamp",
        "cutoff_ms",
        "base_wei",
        "next_base_wei",
        "x",
        "gas_used",
        "gas_limit",
        "p50_source_height",
        "p50_wei",
        "all_tx_gas_weighted_p50_wei",
    ]
    blocks = pd.read_parquet(folder / "blocks.parquet", columns=fields).set_index("parent_height")
    eligible = pd.read_parquet(folder / "episodes.parquet", columns=["parent_height"]).parent_height
    if not (
        blocks.day.between("2026-07-06", "2026-07-21").all() and (np.diff(blocks.index) == 1).all()
    ):
        raise ValueError("Expected the contiguous July development cohort")
    train = blocks.loc[(blocks.split == "train") & blocks.warmup_complete]
    for key, field in [("regime_fullness", "x"), ("regime_base", "base_wei")]:
        edges = np.quantile(train[field], [1 / 3, 2 / 3])
        blocks[key] = np.array(["T1", "T2", "T3"])[np.searchsorted(edges, blocks[field])]
    return blocks, pd.Index(eligible), versions.environments(blocks)["history"]


class Evaluator:
    def __init__(self, origins):
        self.blocks, eligible, self.env = _market()
        self.origins = h = np.asarray(origins)
        if (
            h.ndim != 1
            or h.dtype.kind not in "iu"
            or not len(h)
            or (h[1:] <= h[:-1]).any()
            or (eligible.get_indexer(h) < 0).any()
        ):
            raise ValueError("Expected sorted, unique, eligible July origins")
        self.common = self.blocks.loc[h, ["day", "cutoff_ms", "regime_fullness", "regime_base"]]
        self.children = h[:, None] - self.env.first + np.arange(1, 6)

    def references(self, penalty):
        """Frozen rolling + parent P50 and the three ramps, capped at floor(M)."""
        plans = historical.baseline_plans(self.origins, self.blocks, penalty)
        return {key: plans[key] for key in versions.POLICIES[1:]}

    def hazards(self, tips, indices=None):
        """[origin, decision, first submit, tip]. Future first submits have zero mass.

        For fresh orders without rivals, history has four landmark cells
        (parent price x fullness). Lookup only these, then expand the requested batch.
        """
        tips = np.asarray(tips)
        if tips.ndim != 1 or tips.dtype.kind not in "iu" or not len(tips) or (tips < 0).any():
            raise ValueError("Expected nonnegative integer tips in wei/gas")
        env = self.env
        h = self.origins if indices is None else self.origins[indices]
        # Index the four frozen cells directly without picking representative
        # market observations from any other split.
        index = survival.cell_indices(
            np.arange(1, 6)[:, None],
            0,
            True,
            tips,
            False,
            np.array([0, 0, env.median, env.median])[:, None, None],
            np.array([0, 1, 0, 1])[:, None, None],
            env.median,
        )
        table = env.surface["history"][index].astype(np.float32)
        result = np.zeros((len(h), 5, 5, len(tips)), dtype=np.float32)
        for submit in range(5):
            i = h - env.first + submit
            key = 2 * (env.base[i] >= env.median) + (env.full[i] >= 1)
            for step in range(submit, 5):
                result[:, step, submit] = table[key, step - submit]
        return result

    def score(self, plan, penalty, name, delay=False, *, physical=False):
        """Score a persistent surviving path in wei/gas, returning additive gwei/gas.

        The sender carries the latest submitted bid. Only visibility changes
        under delay. Initial submission remains immediate, age never resets.
        """
        plan = np.asarray(plan)
        if (
            plan.shape != (len(self.origins), 5)
            or plan.dtype.kind != "i"
            or (plan < -1).any()
            or (np.diff(plan, axis=1) < 0).any()
            or not np.isfinite(penalty)
            or penalty <= 0
            or (plan > penalty).any()
        ):
            raise ValueError("Invalid bid path or penalty")
        prev = np.column_stack((np.full(len(plan), -1), plan[:, :-1]))
        raised = (prev >= 0) & (plan > prev)
        visible = np.where(raised, prev, plan) if delay else plan
        feasible = self.env.gas[self.children] >= 21_000
        frame = historical.score(
            self.env,
            self.origins,
            self.common,
            self.blocks,
            visible,
            penalty,
            name,
            can_include=feasible if physical else None,
        )
        checked(frame, self.origins, name, self.env.base[self.children], visible, penalty)
        mass, reach = economics.outcome(frame[[f"p_{j}" for j in range(1, 6)]].to_numpy())
        frame["impossible_mass"] = (mass * ~feasible).sum(axis=1)
        frame["replacement_mass"] = (reach * raised).sum(axis=1)
        # A visible old bid may be covered by the fixed-hash surface. The actual
        # decision to publish a second version still has no such support.
        exposed = np.maximum.accumulate(raised, axis=1)
        frame["post_raise_attempt_mass"] = (reach * exposed).sum(axis=1)
        frame["unsupported_visible_mass"] = frame.unsupported_attempt_mass
        cols = [f"support_{j}" for j in range(1, 6)]
        frame[cols] = frame[cols].to_numpy() & ~exposed
        unsupported = (plan >= 0) & ~frame[cols].to_numpy()
        frame["unsupported_attempt_mass"] = (reach * unsupported).sum(axis=1)
        frame["unsupported_pending_mass"] = (reach * unsupported * (prev >= 0)).sum(axis=1)
        frame = frame.rename(columns={f"q_{j}": f"visible_{j}" for j in range(1, 6)})
        frame[versions.Q] = plan
        return frame
