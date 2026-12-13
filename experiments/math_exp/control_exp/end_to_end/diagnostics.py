"""Reconcile reported economic effects, support bounds and execution sensitivities."""

from pathlib import Path

import numpy as np
import pandas as pd

from .study import INC, MAIN, OUT


def economic(frame):
    return frame.assign(
        paid=frame.base_paid + frame.priority_paid,
        objective=frame.base_paid + frame.priority_paid + frame.penalty,
        reliability=frame[INC].sum(axis=1),
    )


def paired(frame, candidate, reference, selected):
    fields = ["objective", "paid", "base_paid", "priority_paid", "penalty", "reliability"]
    a = frame.loc[frame.policy.eq(candidate)].set_index("origin").loc[selected].sort_index()
    b = frame.loc[frame.policy.eq(reference)].set_index("origin").loc[selected].sort_index()
    if not a.index.equals(b.index):
        raise ValueError("unmatched")
    diff = a[fields] - b[fields]
    days = a.day.unique()
    rng = np.random.default_rng(2026)
    g = rng.integers(len(days), size=(5000, len(days)))
    groups = diff.groupby(a.day).sum().reindex(days).to_numpy()[g].sum(axis=1)
    n = a.groupby("day").size().reindex(days).to_numpy()[g].sum(axis=1)
    ci = np.quantile(groups / n[:, None], [0.025, 0.975], axis=0)
    return [
        dict(
            candidate=candidate,
            reference=reference,
            n=len(a),
            metric=field,
            candidate_level=a[field].mean(),
            reference_level=b[field].mean(),
            delta=diff[field].mean(),
            lo=ci[0, j],
            hi=ci[1, j],
        )
        for j, field in enumerate(fields)
    ]


def main():
    directory = OUT / "analysis"
    directory.mkdir(exist_ok=True)
    total = economic(pd.read_parquet(OUT / "replay/test/exact.parquet"))
    all_h = np.sort(total.origin.unique())
    roll = pd.read_parquet(OUT / "rolling_actions.parquet").set_index("origin").loc[all_h]
    direct_h = roll.index[roll.submit_parent.eq(roll.tip_p50_source_height)].to_numpy()
    samples = {"all": all_h, "direct_rolling_p50": direct_h}
    out = []
    for model in MAIN:
        timing = model + "_timing_p50"
        comparisons = [
            (model, "rolling_p50"),
            (model, timing),
            (timing, "rolling_p50"),
            (timing, "immediate_p50"),
            (model, "rolling_visible_p50"),
        ]
        comparisons.extend((model, "laurent_" + str(alpha)) for alpha in [80, 90, 95, 99])
        for a, b in comparisons:
            for name, ids in samples.items():
                out.extend(dict(sample=name, **r) for r in paired(total, a, b, ids))
    for a, b in [("bellman_sequential", "bellman_ar"), ("immediate_p50", "rolling_p50")]:
        out.extend(dict(sample="all", **r) for r in paired(total, a, b, all_h))
    pd.DataFrame(out).to_csv(directory / "controlled_contrasts.csv", index=False)
    from .execution import load_environment

    env = load_environment(Path.cwd())
    fine = pd.read_parquet(OUT / "bellman_fine_grid.parquet")
    fine_runs, grid_changes = [], []
    for (role, name), grid in fine.groupby(["split", "policy"]):
        bids = grid.pivot(index="parent_height", columns="step", values="q_wei")
        g = env.replay(
            bids.index.to_numpy(),
            bids.fillna(-1).to_numpy(dtype=np.int64),
            grid.M_wei.iloc[0],
            name,
            mode="compact",
        )
        fine_runs.append(g.assign(split=role))
        base = name.removesuffix("_fine_grid")
        orig = pd.read_parquet(OUT / "replay" / role / "exact.parquet")
        both = economic(pd.concat([g, orig[orig.policy.eq(base)]], ignore_index=True))
        grid_changes.extend(dict(split=role, **r) for r in paired(both, name, base, bids.index))
    pd.concat(fine_runs).to_parquet(directory / "fine_grid_episodes.parquet", index=False)
    pd.DataFrame(grid_changes).to_csv(directory / "fine_grid_effect.csv", index=False)
    stress_rows = []
    for scenario in ["test", "test_age_reset", "test_shared_rank"]:
        outcomes = economic(pd.read_parquet(OUT / "replay" / scenario / "exact.parquet"))
        for model in MAIN:
            stress_rows.extend(
                dict(scenario=scenario, **r) for r in paired(outcomes, model, "rolling_p50", all_h)
            )
    stress = pd.DataFrame(stress_rows)
    stress.to_csv(directory / "execution_stress_paired.csv", index=False)
    plot_stress(stress, directory)
    # Conditional on the estimated hazards inside support. Extremes are policy-wise.
    cols = pd.read_parquet(OUT / "replay/test/bounds.parquet")
    b = cols.groupby("policy").mean(numeric_only=True).drop(columns="origin")
    for key in ["paid", "objective"]:
        for side in ["lower", "upper"]:
            b[key + "_" + side] /= 1e9
    b["unsupported_attempt_fraction"] = b.unsupported_attempt_mass / b.attempt_mass
    b.to_csv(directory / "bounds_summary.csv")
    # Alpha calibration on actual policy decisions is counterfactual, independently simulated here.
    lbf = pd.read_parquet(OUT / "laurent_actions.parquet").rename(
        columns={"parent_height": "origin"}
    )
    paired_lbf = []
    for alpha, group in lbf.loc[lbf.origin.isin(all_h)].groupby("alpha"):
        name = "laurent_" + str(round(alpha * 100))
        e = total[total.policy.eq(name)].set_index("origin").loc[group.origin]
        paired_lbf.append(
            dict(
                alpha=alpha,
                n=len(e),
                feasible=group.feasible.mean(),
                predicted_inclusion_common=e.reliability.mean(),
                gap_common_vs_target=e.reliability.mean() - alpha,
                below_target_fraction=(e.reliability < alpha).mean(),
                mean_q_wei=group.q_wei.mean(),
                distinct_q=group.q_wei.nunique(),
            )
        )
    pd.DataFrame(paired_lbf).to_csv(directory / "laurent_targets.csv", index=False)


def plot_stress(rows, directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [
        "Tentativi condizionatamente indipendenti",
        "Età azzerata al rilancio",
        "Difficoltà persistente",
    ]
    scenarios = ["test", "test_age_reset", "test_shared_rank"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, metric, scale, unit in zip(
        axes,
        ["objective", "reliability"],
        [1, 100],
        ["Costo obiettivo (gwei/gas)", "Inclusione (punti percentuali)"],
        strict=True,
    ):
        f = (
            rows[rows.candidate.eq("bellman_ar") & rows.metric.eq(metric)]
            .set_index("scenario")
            .loc[scenarios]
        )
        x = f.delta.to_numpy() * scale
        ax.errorbar(
            x,
            np.arange(3),
            xerr=np.vstack([x - f.lo.to_numpy() * scale, f.hi.to_numpy() * scale - x]),
            fmt="o",
            capsize=4,
            color="#176760",
        )
        ax.axvline(0, color="#565656", linewidth=1)
        ax.set_xlabel(unit)
        ax.grid(axis="x", alpha=0.22)
        ax.set_ylim(2.5, -0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(3), labels)
    fig.suptitle("Bellman AR meno KAIROS + P50", fontweight="bold")
    fig.text(
        0.01,
        0.02,
        "Medie su 13.141 origini simulate. Intervalli appaiati per giorno UTC (due giorni).",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(directory / "execution_stress.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
