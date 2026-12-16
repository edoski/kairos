"""Independent checks on exported ratios, daily totals, pairings and reproducibility."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze import contrast
from .experiment import CASH, CFG, FIXED, HERE, ROLL, check_inputs, study, summary


def verify(dest, existing):
    check_inputs()
    receipt = dest / "sha256.json"
    files = [HERE / "config.json", HERE / "run.sh", *HERE.glob("*.py")]
    hashes = {
        "source": {p.name: study.sha(p) for p in sorted(files)},
        "results": {
            p.name: study.sha(p)
            for p in sorted(dest.iterdir())
            if p.is_file() and p != receipt and not p.name.startswith(".")
        },
    }
    if existing:
        assert json.loads(receipt.read_text()) == hashes, "Different study code or results"
    zero = pd.DataFrame(np.zeros((1, len(CASH))), columns=CASH)
    zero["no_submit"] = 1
    test = summary(zero)
    assert test["zero_inclusions"] and np.isnan(test["cost_incl"]) and np.isnan(test["wait_blocks"])
    assert not contrast(test, test)["comparable"]
    panel = pd.read_csv(dest / "frontiera.csv")
    assert panel.n.eq(sum(CFG["cohort_utc"].values())).all()
    assert not panel.duplicated(["scenario", "policy"]).any()
    assert (dest / "frontiera.png").stat().st_size > 10000
    np.testing.assert_allclose(
        panel.inclusion_pct + panel.no_submit_pct + panel.pending_pct, 100, atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        panel.cost_incl, panel.base_incl + panel.tip_incl, atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        panel.spend_origin, panel.cost_incl * panel.inclusion_pct / 100, atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        panel.included_mass, panel.inclusion_pct * panel.n / 100, atol=1e-10, rtol=0
    )
    instant = panel[panel.scenario == "instant"].set_index("policy")
    scans = instant[instant.M_gwei.notna()]
    assert set(CFG["grid_gwei"]) <= set(scans.M_gwei)
    assert scans.bids_over_M.eq(0).all()
    assert not pd.read_csv(dest / "controllo_limite.csv").changed_paths.any()
    assert pd.read_csv(dest / "riproduzione.csv").max_error.max() <= 1e-12
    paths = pd.read_parquet(dest / "percorsi.parquet")
    assert paths.origin.is_unique and paths.origin.is_monotonic_increasing
    assert paths.day.value_counts().to_dict() == CFG["cohort_utc"]
    for name, row in scans.iterrows():
        q = np.stack(paths[name])
        assert q.shape == (len(paths), 5) and (np.diff(q, axis=1) >= 0).all()
        assert np.any(q != np.stack(paths["M4"]), axis=1).sum() == row.changed_paths_M4
        np.testing.assert_allclose((q[:, -1] < 0).mean() * 100, row.no_submit_pct, atol=1e-12)
    full = panel.set_index(["scenario", "policy"])
    days = pd.read_csv(dest / "giorni.csv").set_index(["scenario", "policy", "day"])
    for key, part in days.groupby(level=[0, 1]):
        total = full.loc[key]
        assert part.n.sum() == total.n
        for metric in (
            "cost_incl",
            "wait_blocks",
            "base_incl",
            "tip_incl",
            "spend_origin",
            "inclusion_pct",
        ):
            weight = part.n if metric in ("spend_origin", "inclusion_pct") else part.included_mass
            np.testing.assert_allclose(
                np.average(part[metric], weights=weight), total[metric], atol=1e-11, rtol=0
            )
    metrics = dict(
        inclusion_pp="inclusion_pct",
        paid_if_included="cost_incl",
        paid="spend_origin",
        blocks_if_included="wait_blocks",
    )
    for filename, rows in [("appaiati", full), ("delta_giorni", days)]:
        paired = pd.read_csv(dest / f"{filename}.csv")
        if filename == "appaiati":
            assert paired.clusters.eq(16).all()
        for row in paired.itertuples():
            period = (row.day,) if filename == "delta_giorni" else ()
            a = rows.loc[(row.scenario, row.policy, *period)]
            b = rows.loc[(row.scenario, row.comparator, *period)]
            k = metrics[row.metric]
            np.testing.assert_allclose(a[k] - b[k], row.delta, atol=1e-10, rtol=0)
    comparisons = pd.read_csv(dest / "confronti.csv")
    assert len(comparisons) == len(panel.dropna(subset=["M_gwei"])) * len(FIXED)
    for row in comparisons.itertuples():
        a, b = full.loc[(row.scenario, row.policy)], full.loc[(row.scenario, row.comparator)]
        assert row.comparable == (
            abs(a.inclusion_pct - b.inclusion_pct) <= 0.1
            and abs(a.wait_blocks - b.wait_blocks) <= 0.25
        )
        np.testing.assert_allclose(
            row.delta_cost_incl_pct, 100 * (a.cost_incl / b.cost_incl - 1), atol=1e-10
        )
    assert np.isclose(instant.loc[ROLL, "inclusion_pct"], 88.7692382865908)
    if not existing:
        with receipt.open("x") as out:
            json.dump(hashes, out, indent=2)
    print(
        f"PASS {len(scans)} M values, {len(comparisons)} contrasts, daily ratios and paths"
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]), "--verify" in sys.argv)
