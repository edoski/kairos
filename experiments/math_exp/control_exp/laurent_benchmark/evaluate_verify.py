"""Reconcile per-origin first hits, money and original archived July counterfactuals."""

import argparse
import json

import numpy as np
import pandas as pd

from ..e2e_validation import economics, fixed_marginals
from ..end_to_end import execution, study
from .evaluate import OUT


def verify(stage):
    receipt = json.loads((OUT / f"{stage}.json").read_text())
    path = OUT / f"{stage}.parquet"
    if receipt["sha256"] != execution._digest(path):
        raise ValueError("Panel digest mismatch")
    for source, value in receipt["input_sha256"].items():
        if execution._digest(source) != value:
            raise ValueError(f"Changed input {source}")
    split = "validation" if stage == "pilot" else stage
    market = pd.read_parquet(
        study.OUT / "cohort/blocks.parquet", columns=["parent_height", "base_wei", "cutoff_ms"]
    ).set_index("parent_height")
    columns = [
        "origin",
        "policy",
        "scenario",
        "sigma",
        "M_wei",
        "M_common_wei",
        "inclusion",
        "paid",
        "objective",
        "objective_policy_M",
        "base_paid",
        "priority_paid",
        "pending",
        "no_submit",
        "submit_step",
        "submit_seconds",
        "latency_sec_numerator",
        "submit_to_inclusion_sec_numerator",
        "latency_numerator",
        *study.INC,
        *[f"q_{k}" for k in range(1, 6)],
    ]
    before = receipt["origins"]

    def panels():
        for label in receipt["scenarios"]:
            df = pd.read_parquet(path, columns=columns, filters=[("scenario", "==", label)])
            keys = ["policy", "sigma"]
            if (
                df.duplicated(["origin", *keys]).any()
                or df.groupby(keys).ngroups != receipt["policy_configurations"]
            ):
                raise ValueError(f"{label}: duplicated or incomplete policy panel")
            for (name, sigma), group in df.groupby(keys):
                yield label, name, sigma, group

    original, fixed, improved = {}, {}, {}
    residuals = []

    def diff(a, b):
        err = np.abs(np.asarray(a) - np.asarray(b))
        if not np.isfinite(err).all() or err.max(initial=0) > 2e-12:
            raise ValueError(f"Per-origin verification failed: {err.max()}")
        return err.max(initial=0)

    for scenario, name, sigma, group in panels():
        g = group.sort_values("origin").set_index("origin")
        if len(g) != before:
            raise ValueError("Policy missing origins")
        h = g.index.to_numpy()
        bids = g[[f"q_{k}" for k in range(1, 6)]].to_numpy()
        ps = g[study.INC].to_numpy()
        if (
            (ps < -1e-14).any()
            or (ps[bids < 0] != 0).any()
            or (np.diff(bids) < 0).any()
            or (bids > g.M_wei.to_numpy()[:, None]).any()
        ):
            raise ValueError("Infeasible action, hit or transport")
        costs = (
            market.loc[(h[:, None] + np.arange(1, 6)).ravel(), "base_wei"].to_numpy().reshape(-1, 5)
        )
        times = (
            market.loc[(h[:, None] + np.arange(1, 6)).ravel(), "cutoff_ms"]
            .to_numpy()
            .reshape(-1, 5)
        )
        elapsed = (times - market.loc[h, "cutoff_ms"].to_numpy()[:, None]) / 1000 - 1
        included = ps.sum(axis=1)
        paid = (ps * (np.maximum(bids, 0) + costs)).sum(axis=1) / 1e9
        never = bids[:, -1] < 0
        first = np.where(never, np.nan, 6 - np.sum(bids >= 0, axis=1))
        np.testing.assert_array_equal(g.submit_step, first)
        offset = np.where(never, 0, first - 1).astype(int)
        wait_sec = (
            market.loc[h + offset, "cutoff_ms"].to_numpy() - market.loc[h, "cutoff_ms"].to_numpy()
        ) / 1000
        np.testing.assert_array_equal(g.submit_seconds, np.where(never, np.nan, wait_sec))
        errs = [
            diff(included, g.inclusion),
            diff(g.paid, paid),
            diff(g.objective, paid + (1 - included) * g.M_common_wei / 1e9),
            diff(g.objective_policy_M, paid + (1 - included) * g.M_wei / 1e9),
            diff(g.no_submit, never.astype(float)),
            diff(g.pending, (1 - included) * (~never)),
            diff(g.base_paid, (ps * costs).sum(axis=1) / 1e9),
            diff(g.priority_paid, (ps * np.maximum(bids, 0)).sum(axis=1) / 1e9),
            diff(g.latency_numerator, ps @ np.arange(1, 6)),
            diff(g.latency_sec_numerator, (ps * elapsed).sum(axis=1)),
            diff(
                g.submit_to_inclusion_sec_numerator,
                (ps * (elapsed - wait_sec[:, None])).sum(axis=1),
            ),
        ]
        ref_error = None
        if sigma == 4 and scenario == "frozen":
            if not original:
                old = pd.read_parquet(
                    study.OUT / f"replay/{split}/exact.parquet",
                    columns=["origin", "policy", "priority_paid", "base_paid", *study.INC],
                )
                original.update({n: v.set_index("origin") for n, v in old.groupby("policy")})
            if name in original:
                cols = ["priority_paid", "base_paid", *study.INC]
                ref_error = diff(g[cols], original[name].loc[h, cols])
        if scenario == "primary":
            if sigma not in improved:
                filename = "improved" if sigma == 4 else f"improved_m{sigma}"
                old = pd.read_parquet(
                    economics.OUT / f"{split}/{filename}.parquet",
                    columns=["origin", "policy", "paid", "objective", "inclusion"],
                )
                improved[sigma] = {n: v.set_index("origin") for n, v in old.groupby("policy")}
            if name in improved[sigma]:
                ref = improved[sigma][name].loc[h]
                ref_error = max(
                    diff(g.paid, ref.paid),
                    diff(g.objective_policy_M, ref.objective),
                    diff(g.inclusion, ref.inclusion),
                )
        if sigma == 4 and scenario in ("slot", "catch_up"):
            if not fixed:
                old = pd.read_parquet(
                    fixed_marginals.OUT / f"{split}.parquet",
                    columns=["origin", "policy", "coupling", "paid", "inclusion", "objective"],
                )
                fixed.update(
                    {k: v.set_index("origin") for k, v in old.groupby(["coupling", "policy"])}
                )
            if (scenario, name) in fixed:
                cols = ["paid", "inclusion", "objective"]
                ref_error = diff(g[cols], fixed[(scenario, name)].loc[h, cols])
        residuals.append(
            dict(
                scenario=scenario,
                policy=name,
                sigma=int(sigma),
                n=len(g),
                max_account_error=max(errs),
                max_archive_error=ref_error,
            )
        )
    record = pd.DataFrame(residuals)
    if record.n.sum() != receipt["rows"]:
        raise ValueError("Incomplete panel row count")
    record.to_csv(OUT / f"{stage}_verification.csv", index=False)
    print(
        f"{stage}: verified {record.n.sum()} rows, {record.max_archive_error.notna().sum()} paired "
        f"archived panels, worst accounting error {record.max_account_error.max():.2g}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "validation", "test"])
    verify(parser.parse_args().stage)
