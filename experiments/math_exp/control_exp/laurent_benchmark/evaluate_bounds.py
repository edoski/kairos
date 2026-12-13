"""Conservative conditional contrasts under unknown controlled inclusion hazards."""

import argparse
import json

import numpy as np
import pandas as pd

from ..e2e_validation import survival
from ..end_to_end import execution, study
from .evaluate import OUT


def contrast(qa, qb, pa, pb, sa, sb, cash_a, cash_b, terminal):
    """Identical actions have one outcome along a common history; suffixes may diverge."""
    prefix = np.logical_and.accumulate(qa == qb, axis=1)
    np.testing.assert_array_equal(pa[prefix], pb[prefix])
    np.testing.assert_array_equal(sa[prefix], sb[prefix])
    la, ua, lb, ub = [np.full(len(qa), terminal, dtype=float) for _ in range(4)]
    dl, du = np.zeros(len(qa)), np.zeros(len(qa))
    for j in reversed(range(5)):
        same = qa[:, j] == qb[:, j]
        ma, mb = cash_a[:, j], cash_b[:, j]
        a, b = pa[:, j], pb[:, j]
        free_a = (qa[:, j] >= 0) & ~sa[:, j]
        free_b = (qb[:, j] >= 0) & ~sb[:, j]
        la = np.where(free_a, np.minimum(la, ma), a * ma + (1 - a) * la)
        ua = np.where(free_a, np.maximum(ua, ma), a * ma + (1 - a) * ua)
        lb = np.where(free_b, np.minimum(lb, mb), b * mb + (1 - b) * lb)
        ub = np.where(free_b, np.maximum(ub, mb), b * mb + (1 - b) * ub)
        dl = np.where(same, np.where(free_a, np.minimum(0.0, dl), (1 - a) * dl), la - ub)
        du = np.where(same, np.where(free_a, np.maximum(0.0, du), (1 - a) * du), ua - lb)
    if np.any(dl > du + 1e-13):
        raise ValueError("Reversed bounds")
    return dl, du


def panel(stage, rule_file, rules, scenario):
    env = (
        execution.load_environment(".") if scenario == "frozen" else survival.load_environment(".")
    )
    df = pd.read_parquet(
        OUT / f"{stage}.parquet",
        filters=[("scenario", "==", scenario)],
        columns=[
            "origin",
            "policy",
            "sigma",
            "M_common_wei",
            "inclusion",
            "paid",
            "objective",
            *[f"q_{j}" for j in range(1, 6)],
        ],
    )
    g = {
        (n, s): v.sort_values("origin").set_index("origin")
        for (n, s), v in df.groupby(["policy", "sigma"])
    }
    m4 = df.M_common_wei.unique().item() / 1e9
    h = g[("bellman_ar", 4)].index.to_numpy()
    fees = env.base[h[:, None] - env.first + np.arange(1, 6)] / 1e9
    paths = {}
    for k, v in g.items():
        np.testing.assert_array_equal(h, v.index)
        bids = v[[f"q_{i}" for i in range(1, 6)]].to_numpy()
        p, support = env.hazards(h, bids)
        # Observational support alone does not identify a prescribed increase after survival.
        raised = np.column_stack(
            (np.zeros(len(bids), bool), (bids[:, :-1] >= 0) & (np.diff(bids) > 0))
        )
        paths[k] = (bids, p, support & ~np.maximum.accumulate(raised, axis=1))
    plans = list(k[0] for k in g if k[0].startswith("laurent_"))
    rows = []
    for sigma in (3, 4, 5):
        for model in study.MAIN:
            matched = [
                r
                for r in rules
                if r["scenario"] == scenario
                and r["model"] == model
                and r["sigma"] == sigma
                and r["left"] is not None
            ]
            endpoints = (
                plans
                if scenario == "primary"
                else sorted({r[key] for r in matched for key in ("left", "right")})
            )
            for restrict in (True, False):
                qa, pa, sa = paths[(model, sigma)]
                cash_a = fees + np.maximum(qa, 0) / 1e9
                values = {}
                for name in endpoints:
                    qb, pb, sb = paths[(name, 4)]
                    cash_b = fees + np.maximum(qb, 0) / 1e9
                    for metric, ma, mb, terminal in (
                        ("inclusion", np.ones_like(qa), np.ones_like(qb), 0.0),
                        ("paid", cash_a, cash_b, 0.0),
                        ("objective", cash_a, cash_b, m4),
                    ):
                        lo, hi = contrast(
                            qa, qb, pa, pb, sa & restrict, sb & restrict, ma, mb, terminal
                        )
                        delta = (g[(model, sigma)][metric] - g[(name, 4)][metric]).to_numpy()
                        if (delta < lo - 2e-13).any() or (delta > hi + 2e-13).any():
                            raise ValueError(f"{scenario} estimate outside admissible interval")
                        values[(name, metric)] = (lo.mean(), hi.mean(), delta.mean())
                for r in matched:
                    w = r["right_weight"]
                    for metric in ("paid", "objective", "inclusion"):
                        left = np.array(values[(r["left"], metric)])
                        right = np.array(values[(r["right"], metric)])
                        values[(f"mixture_{r['family']}_for_{model}_m{sigma}", metric)] = (
                            1 - w
                        ) * left + w * right
                for (other, metric), (lo, hi, d) in values.items():
                    if scenario != "primary" and not other.startswith("mixture_"):
                        continue
                    rows.append(
                        dict(
                            scenario=scenario,
                            model=model,
                            sigma=sigma,
                            reference=other,
                            metric=metric,
                            lower=lo,
                            upper=hi,
                            point=d,
                            assumption="fix_supported" if restrict else "all_hazards_free",
                            origins=len(h),
                            validation_rule_sha256=execution._digest(rule_file),
                        )
                    )
    return rows


def run(stage, calibrated):
    rule_file = (
        OUT.parent
        / "metrics"
        / ("validation_matching.json" if calibrated else "validation_matching_raw.json")
    )
    rules = json.loads(rule_file.read_text())["rules"]
    tab = pd.DataFrame(panel(stage, rule_file, rules, "primary"))
    tab.to_csv(OUT / f"{stage}_paired_bounds.csv", index=False)
    secondary = []
    for scenario in sorted(
        {r["scenario"] for r in rules if r["scenario"] != "primary" and r["left"] is not None}
    ):
        secondary.extend(panel(stage, rule_file, rules, scenario))
    pd.DataFrame(secondary, columns=tab.columns).to_csv(
        OUT / f"{stage}_matched_bounds_scenarios.csv", index=False
    )
    print(
        f"{stage}: {len(tab)} primary sensitivity bounds, {len(secondary)} secondary mixture bounds"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validation", "test"])
    parser.add_argument("--calibrated", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.calibrated)
