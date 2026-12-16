"""Reproduce the original runs before optimizing the same bid menu at different M."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .experiment import (
    CFG,
    FIXED,
    GWEI,
    KEY,
    REPRO,
    ROLL,
    Experiment,
    bellman,
    mix,
    solver,
    summary,
    versions,
)


def compute(dest):
    ex = Experiment()
    refs, checks = ex.reproduce()
    pd.DataFrame(checks).to_csv(dest / "riproduzione.csv", index=False)
    m3, m4, m5 = (bellman.parameters(k)[0] for k in (3, 4, 5))
    ref_plan = refs["base"][versions.Q].to_numpy()
    fixed = {name: refs[name] for name in FIXED[:-1]}
    fixed["ramp_mix"] = mix(fixed, ex.mix)
    target = {name: summary(df)["inclusion_pct"] for name, df in fixed.items()}
    snapshot = summary(refs["base"])
    base_pct = snapshot["inclusion_pct"]
    levels = {m4: "M4", m3: "M3", m5: "M5"}
    data, plans, reasons = {}, {}, {}

    def add(m, reason):
        if m in data:
            return data[m]
        name = levels.get(m, f"M={m / GWEI:.9f}".rstrip("0").rstrip("."))
        q = bellman.choose_paths(ex.scores(m, ex.menu), ex.menu)
        frame = ex.evaluate(q, name)
        if m in levels:
            orig = refs["base" if m == m4 else "base_" + levels[m].lower()]
            np.testing.assert_array_equal(q, orig[versions.Q])
            for key in ["paid", "inclusion", "mass_steps"]:
                np.testing.assert_array_equal(frame[key], orig[key])
        delta = q != ref_plan
        row = dict(
            policy=name,
            M_gwei=m / GWEI,
            reason=reason,
            **summary(frame),
            changed_paths_M4=delta.any(axis=1).sum(),
            changed_slots_M4=delta.sum(),
            max_tip_wei=q.max(),
            bids_over_M=(q > m).sum(),
            unsupported_attempt_pct=100
            * frame.unsupported_attempt_mass.sum()
            / frame.attempt_mass.sum()
            if frame.attempt_mass.sum()
            else np.nan,
            **{f"changed_slot_{i + 1}": v for i, v in enumerate(delta.sum(axis=0))},
        )
        print(
            name,
            reason,
            f"{row['inclusion_pct']:.7f}% {row['cost_incl']:.9f} {row['wait_blocks']:.5f}",
            "changes",
            row["changed_paths_M4"],
            flush=True,
        )
        data[m], plans[m], reasons[m] = row, q, reason
        return row

    for m in [m4, m3, m5]:
        add(m, "reference")
    for x in CFG["grid_gwei"]:
        add(round(x * GWEI), "grid")

    edges = {}

    def bracket(lo, hi, predicate, resolution, name):
        # Keep actual tested endpoints. No simulated interpolation of actions or outcomes.
        assert predicate(data[lo]) and not predicate(data[hi])
        while hi - lo > resolution:
            assert np.any(plans[lo] != plans[hi])
            mid = round((lo + hi) / 2)
            if predicate(add(mid, name)):
                lo = mid
            else:
                hi = mid
        edges[name] = [data[lo]["policy"], data[hi]["policy"]]
        return lo, hi

    # Lower edge of the service plateau. The exact action plateau ends earlier.
    edge, inside = bracket(
        2 * GWEI,
        2.5 * GWEI,
        lambda r: base_pct - r["inclusion_pct"] > CFG["inclusion_tolerance_pp"],
        1_000_000,
        "plateau_service",
    )
    bracket(m3, m4, lambda r: r["changed_paths_M4"] > 0, 2_500_000, "first_change")
    bracket(
        2.5 * GWEI,
        m3,
        lambda r: r["changed_paths_M4"] > len(ex.origins) / 2,
        5_000_000,
        "majority_change",
    )
    bracket(
        125_000_000, 250_000_000, lambda r: r["inclusion_pct"] < target[ROLL], 10_000, "rolling"
    )
    for low, high in zip(CFG["grid_gwei"][1:], CFG["grid_gwei"][:-1], strict=True):
        lo, hi = round(low * GWEI), round(high * GWEI)
        if not np.array_equal(plans[lo], plans[hi]):
            add((lo + hi) // 2, "changed_actions")
    # Localize crossings with individual ramps where bracketed. No new mixture weights.
    for name in ["rise_10_100m", "rise_3_30m"]:
        lo = max(m for m in data if data[m]["inclusion_pct"] < target[name])
        hi = min(m for m in data if m > lo and data[m]["inclusion_pct"] >= target[name])
        bracket(lo, hi, lambda r, t=target[name]: r["inclusion_pct"] < t, 2_000_000, name)
    near = min(data, key=lambda x: abs(data[x]["inclusion_pct"] - target[ROLL]))
    focus = [m4, inside, edge, 2 * GWEI, 750_000_000, near]
    selected = [data[m]["policy"] for m in dict.fromkeys(focus)]
    print("Selected", selected, "brackets", edges, flush=True)
    table = pd.DataFrame(data.values()).sort_values("M_gwei", ascending=False)
    table.to_csv(dest / "sweep.csv", index=False)
    paths = ex.common.reset_index().rename(columns={"parent_height": "origin"})[KEY].copy()
    for m in data:
        paths[data[m]["policy"]] = list(plans[m])
    paths.to_parquet(dest / "percorsi.parquet", index=False, compression="zstd")
    info = dict(
        anchors_wei=[m3, m4, m5],
        menu_wei=ex.menu.tolist(),
        mix=ex.mix,
        brackets=edges,
        selected=selected,
        near=data[near]["policy"],
        archived_fields=REPRO,
        score_checks=len(ex.origins)
        * 5
        * sum(len(bellman.parameters(k)[1]) + 1 for k in (3, 4, 5)),
    )
    (dest / "selection.json").write_text(json.dumps(info, indent=2) + "\n")
    # Truncate the historical grid exactly as parameters() does, without creating new bids.
    # This control leaves the primary experiment and all benchmark plans untouched.
    caps = []
    for m in data:
        if reasons[m] not in ("reference", "grid") and m not in focus:
            continue
        menu = bellman.parameters(5)[1]
        menu = menu[menu <= m]
        coupled = solver.action_scores(ex.model, ex.bands, ex.states, ex.fees, menu, m, ex.curve)
        q = bellman.choose_paths(coupled, menu)
        changed = (q != plans[m]).any(axis=1).sum()
        caps.append(
            dict(
                policy=data[m]["policy"],
                M_gwei=m / GWEI,
                menu_size=len(menu),
                changed_paths=changed,
                **summary(ex.evaluate(q, "cap", m)),
            )
        )
    pd.DataFrame(caps).to_csv(dest / "controllo_limite.csv", index=False)
    print("Coupled checks", len(caps), "changed paths", sum(c["changed_paths"] for c in caps))


if __name__ == "__main__":
    compute(Path(sys.argv[1]))
