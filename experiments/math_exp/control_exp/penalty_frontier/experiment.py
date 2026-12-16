"""Offline-only penalty sensitivity, with a fixed set of eligible bids."""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.end_to_end import bellman
from experiments.math_exp.control_exp.full_control import analysis, features, replay, solver, study
from experiments.math_exp.control_exp.version_validation import replay as versions

HERE = Path(__file__).resolve().parent
CFG = bellman.read_config(HERE / "config.json")
ARCHIVE = Path("outputs/control_exp/full_control")
DELAY = ARCHIVE.parent / "version_validation/replay/test/metrics.csv"
ROLL = "rolling_p50"
FIXED = [*versions.POLICIES[1:], "ramp_mix"]
GWEI = 10**9
CASH = ["inclusion", "base_paid", "priority_paid", "paid", "mass_steps", "no_submit", "pending"]
KEY = ["origin", "day", "cutoff_ms"]
REPRO = [
    *versions.Q,
    *versions.BASE,
    *analysis.PROB,
    *analysis.INC,
    *CASH,
    "submit_step",
    "penalty",
    "objective",
    "replacement_mass",
]


def check_inputs():
    manifest = ARCHIVE / "manifest.json"
    assert study.sha(manifest) == CFG["historical_manifest_sha256"]
    assert study.sha(DELAY) == CFG["version_metrics_sha256"]
    ref = bellman.read_config(manifest)
    inputs = {**ref["inputs"], **ref["outputs"]}
    relevant = (
        "full_control/test/origins.parquet",
        "full_control/validation/matching.json",
        "full_control/test/frontier.csv",
        "end_to_end/cohort/blocks.parquet",
        "end_to_end/cohort/episodes.parquet",
        "end_to_end/rolling_actions.parquet",
        "paper_timing/kairos_ethereum_actions.parquet",
        "end_to_end/execution/configuration.json",
        "end_to_end/execution/hazard_surface.parquet",
        "e2e_validation/survival/surface.parquet",
        "e2e_validation/survival/selection.json",
        "phase7_5/configuration.json",
        "phase7_3/critical_kernel_metadata.json",
        "phase7_3/critical_candidate_models.json",
        "protocollo_controllo_candidati.md",
        "end_to_end/bellman.py",
        "full_control/solver.py",
        "full_control/replay.py",
        "e2e_validation/economics.py",
        "e2e_validation/survival.py",
    )
    for suffix in relevant:
        (path,) = [Path(p) for p in inputs if p.endswith(suffix)]
        assert study.sha(path) == inputs[str(path)], path
    assert ref["primary"]["reliability_tolerance"] * 100 == CFG["inclusion_tolerance_pp"]
    assert ref["primary"]["latency_tolerance_blocks"] == CFG["wait_tolerance_blocks"]


class Experiment:
    def __init__(self):
        check_inputs()
        self.origins, self.common, self.blocks = replay.load_cohort("test")
        assert self.common.day.value_counts().to_dict() == CFG["cohort_utc"]
        self.env = versions.environments(self.blocks)["history"]
        models = features.load_models()
        self.model = models["base"]
        self.bands, states, self.fees = features.candidate_states(self.blocks, self.origins, models)
        self.states = states["base"]
        # Same ordinal coordinates as full_control.solver.action_scores. Call the original
        # recurrence directly to let the terminal vary independently of the menu guard.
        self.coords = np.stack([np.zeros_like(self.states), self.states], axis=-1)
        kernels = []
        for k in self.model["kernels"]:
            assert k["prob"].shape == (256, 32, 256)
            cuts = (np.arange(1, len(k["prob"])) - 0.5)[None, :]
            kernels.append(dict(k, cuts1=np.empty(0), cuts2=cuts))
        self.encoded = dict(self.model, kernels=kernels)
        self.curve = bellman.read_config(bellman.PILOT / "phase7_3/critical_candidate_models.json")[
            "models"
        ]["priority_log"]
        self.m4, self.menu = bellman.parameters(4)
        assert len(self.menu) == 22 and self.menu[-1] == int(self.m4)
        (self.mix,) = [
            r
            for r in bellman.read_config(ARCHIVE / "validation/matching.json")
            if r["candidate"] == "base" and r["comparator"] == "rise_30_300m"
        ]
        assert self.mix["method"] == "bracket"

    def scores(self, terminal, menu):
        assert np.isfinite(terminal) and terminal > 0
        return bellman.seq_scores(
            self.fees, self.coords, self.encoded, menu, terminal, self.curve, False
        )

    def evaluate(self, plan, name, cap=None):
        # The legacy scorer checks plan <= penalty. In the fixed-menu experiment it
        # always receives M4, so neither the cap nor the accounting changes with M.
        cap = self.m4 if cap is None else cap
        frame = replay.score(self.env, self.origins, self.common, self.blocks, plan, cap, name)
        study.checked(frame, self.origins, name, self.fees, plan, cap)
        np.testing.assert_array_equal(frame[KEY[1:]], self.common[KEY[1:]])
        mass = frame[analysis.INC].to_numpy()
        for field, amount in [
            ("mass_steps", np.arange(1, 6)),
            ("base_paid", self.fees / GWEI),
            ("priority_paid", np.maximum(plan, 0) / GWEI),
        ]:
            np.testing.assert_allclose(
                frame[field], (mass * amount).sum(axis=1), atol=1e-14, rtol=0
            )
        np.testing.assert_array_equal(frame.no_submit, plan[:, -1] < 0)
        return frame

    def reproduce(self):
        archive = pd.read_parquet(
            ARCHIVE / "test/origins.parquet", filters=[("evaluator", "==", "history")]
        )
        references = {}
        checks = []
        for sigma in (4, 3, 5):
            name = "base" if sigma == 4 else f"base_m{sigma}"
            m, menu = bellman.parameters(sigma)
            scores, original = solver.scores(self.model, self.bands, self.states, self.fees, sigma)
            np.testing.assert_array_equal(original, menu)
            np.testing.assert_array_equal(scores, self.scores(m, menu))
            references[name] = (m, bellman.choose_paths(scores, menu))
        baselines = replay.baseline_plans(self.origins, self.blocks, self.m4)
        references.update({n: (self.m4, baselines[n]) for n in versions.POLICIES[1:]})
        frames = {}
        for name, (m, plan) in references.items():
            prev = archive[archive.policy == name].sort_values("origin")
            np.testing.assert_array_equal(prev.M_wei, m)
            np.testing.assert_array_equal(
                prev[KEY],
                self.common.reset_index().rename(columns={"parent_height": "origin"})[KEY],
            )
            if name.startswith("base"):
                np.testing.assert_array_equal(prev.price_band, self.bands + 1)
                np.testing.assert_array_equal(
                    prev[[f"state_{i}" for i in range(1, 6)]], self.states
                )
            frame = self.evaluate(plan, name, m)
            gap = np.abs(prev[REPRO].to_numpy(float) - frame[REPRO].to_numpy(float)).max()
            assert gap <= 1e-12, (name, gap)
            frames[name] = frame
            checks.append(
                dict(
                    policy=name,
                    original_M_wei=m,
                    paths=len(plan),
                    max_error=gap,
                    inclusion=frame.inclusion.mean(),
                    cost=frame.paid.sum() / frame.inclusion.sum(),
                    wait=frame.mass_steps.sum() / frame.inclusion.sum(),
                )
            )
        print(pd.DataFrame(checks).to_string(index=False), flush=True)
        return frames, checks

    def delay(self, frame):
        born, slots, single = versions.hazard_inputs(frame, self.env)
        times = self.env.time[self.origins[:, None] - self.env.first + np.arange(1, 6)]
        elapsed = np.maximum(0, (times - frame.cutoff_ms.to_numpy()[:, None]) / 1000 - 1)
        hazard = versions.competing(born, slots, single, "delay_1")
        result, _, _ = versions.account(frame.assign(M_wei=self.m4), hazard, born, elapsed)
        result["no_submit"] = frame.no_submit
        result["pending"] = np.where(frame.submit_step > 0, result.terminal_mass, 0)
        # Cross-check independently by replaying the latest visible bid at each cutoff.
        plan = frame[versions.Q].to_numpy()
        visible = plan.copy()
        visible[:, 1:] = np.where(plan[:, :-1] >= 0, plan[:, :-1], plan[:, 1:])
        replayed = self.evaluate(visible, "visible")
        np.testing.assert_allclose(result[CASH], replayed[CASH], rtol=0, atol=1e-13)
        return result


def mix(frames, rule):
    lo, hi = frames[rule["left"]], frames[rule["right"]]
    np.testing.assert_array_equal(lo[KEY], hi[KEY])
    w = rule["weight"]
    mixed = lo[KEY].copy()
    mixed[CASH] = (1 - w) * lo[CASH] + w * hi[CASH]
    return mixed


def summary(frame):
    total = frame[CASH].sum()
    n = len(frame)
    mass = total.inclusion
    denom = mass if mass > 0 else np.nan
    np.testing.assert_allclose(mass + total.pending + total.no_submit, n, atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        total.paid, total.base_paid + total.priority_paid, atol=1e-10, rtol=0
    )
    return dict(
        n=n,
        included_mass=mass,
        inclusion_pct=100 * mass / n,
        wait_blocks=total.mass_steps / denom,
        base_incl=total.base_paid / denom,
        tip_incl=total.priority_paid / denom,
        cost_incl=total.paid / denom,
        spend_origin=total.paid / n,
        no_submit_pct=100 * total.no_submit / n,
        pending_pct=100 * total.pending / n,
        zero_inclusions=mass == 0,
    )
