"""Paired economic evaluation on a fixed cohort and a fixed terminal-cost scenario.

Each input row is one (origin, policy, draw). inc_j is unconditional mass of
first inclusion in block j, and paid components include the zero-cost outcomes.
Using one-hot inc_j gives the same estimands for sampled CRN outcomes.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..stopping_metrics import _draw_counts

GAS = 21_000
INCLUSION = [f"inc_{j}" for j in range(1, 6)]
SUBMIT = [f"sub_{j}" for j in range(1, 6)]
COMPONENTS = ["base_paid", "priority_paid", "penalty", "paid", "objective"]
LEVELS = [*COMPONENTS, "included", "never_submitted", "pending"]
RESAMPLES = 5_000
SEED = 2026


def _check(f, reference):
    required = {"origin", "day", "policy", "submit_step", *INCLUSION, *COMPONENTS[:3]}
    if missing := required - set(f.columns):
        raise ValueError(f"Missing replay fields: {sorted(missing)}")
    if f.empty or f[["origin", "day", "policy"]].isna().any().any():
        raise ValueError("Empty cohort or missing episode identifier")
    if reference not in set(f.policy):
        raise ValueError(f"Missing primary reference {reference}")
    if "draw" not in f:
        f["draw"] = 0
    if f.draw.isna().any() or f.duplicated(["origin", "policy", "draw"]).any():
        raise ValueError("One row per policy, common random draw and origin is required")
    if not f.groupby(["origin", "draw"], observed=True).size().eq(f.policy.nunique()).all():
        raise ValueError("Policies do not cover the same origins and common draws")
    if f.groupby("origin", observed=True).draw.nunique().nunique() != 1:
        raise ValueError("All origins must use the same number of draws")
    values = f[[*INCLUSION, *COMPONENTS[:3]]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid inclusion probabilities or costs")
    submit = f.submit_step.to_numpy(dtype=float)
    if (np.isfinite(submit) & ~np.isin(submit, np.arange(1, 6))).any() or np.isinf(submit).any():
        raise ValueError("submit_step must be a block 1..5 or null")
    inc = values[:, :5]
    if (inc.sum(axis=1) > 1 + 1e-10).any():
        raise ValueError("Inclusion mass exceeds one")
    if np.any((inc > 0) & ~(np.arange(1, 6) >= submit[:, None])):
        raise ValueError("Inclusion cannot occur before submit")
    if ((inc.sum(axis=1) == 0) & (values[:, 5:7].sum(axis=1) > 0)).any():
        raise ValueError("Paid fees on a failed transaction")


def episode_means(frame, reference):
    f = frame.copy()
    _check(f, reference)
    f["day"] = pd.to_datetime(f.day, utc=True).dt.normalize()
    if "cutoff_ms" in f:
        time = pd.to_datetime(f.cutoff_ms, unit="ms", utc=True)
        if not time.dt.normalize().equals(f.day):
            raise ValueError("cutoff_ms and day disagree")
        f["hour"] = time.dt.floor("h")
        f["hours3"] = time.dt.floor("3h")
    metadata = [k for k in f if k in ("day", "hour", "hours3") or k.startswith("regime_")]
    if f[metadata].isna().any().any() or f.groupby("origin")[metadata].nunique().gt(1).any().any():
        raise ValueError("Market information must be shared at the same origin")
    f["included"] = f[INCLUSION].sum(axis=1).clip(upper=1.0)
    f["never_submitted"] = f.submit_step.isna().astype(float)
    f["pending"] = 1 - f.never_submitted - f.included
    f["paid"] = f.base_paid + f.priority_paid
    f["objective"] = f.paid + f.penalty
    for j, sub in enumerate(SUBMIT, start=1):
        f[sub] = f.submit_step.eq(j).astype(float)
    groups = f.groupby(["policy", "origin"], observed=True, sort=True)
    measures = [*LEVELS, *SUBMIT, *INCLUSION]
    return groups[metadata].first().join(groups[measures].mean()).reset_index()


def _conditional_step(mass):
    total = mass.sum()
    if total == 0:
        return np.nan, np.nan
    mean = np.arange(1, 6) @ mass / total
    median = 1 + np.searchsorted(np.cumsum(mass), total / 2)
    return mean, median


def _summaries(episodes):
    summary, timing = [], []
    for policy, f in episodes.groupby("policy", observed=True):
        means = f[LEVELS].mean()
        r = {"policy": policy, "origins": len(f), "days": f.day.nunique(), **means.to_dict()}
        r["included_equivalent_origins"] = f.included.sum()
        r["submitted_equivalent_origins"] = (1 - f.never_submitted).sum()
        for name in COMPONENTS:
            r[f"{name}_eth_per_tx_all"] = means[name] * GAS / 1e9
        for name in ("paid", "base_paid", "priority_paid"):
            conditional = means[name] / means.included if means.included > 0 else np.nan
            r[f"{name}_gwei_per_gas_included"] = conditional
            r[f"{name}_eth_per_tx_included"] = conditional * GAS / 1e9
        for event, cols in (("submit", SUBMIT), ("include", INCLUSION)):
            mass = f[cols].mean().to_numpy()
            r[f"{event}_mean_step"], r[f"{event}_median_step"] = _conditional_step(mass)
            conditional = mass / mass.sum() if mass.sum() else np.full(5, np.nan)
            for block, p in enumerate(mass, start=1):
                timing.append((policy, event, block, p, conditional[block - 1]))
        summary.append(r)
    return pd.DataFrame(summary), pd.DataFrame(
        timing, columns=["policy", "event", "block", "fraction_all_origins", "fraction_given_event"]
    )


def _blocks(frame):
    yield "utc_day", "day", 1
    days = pd.DatetimeIndex(frame.day.unique()).sort_values()
    if len(days) > 3 and np.all(days[1:] - days[:-1] == pd.Timedelta(days=1)):
        yield "3day_circular", "day", 3
    if "hour" in frame:
        yield "utc_hour", "hour", 1
        yield "utc_3hours", "hours3", 1


def _uncertainty(episodes, references, resamples, seed):
    metrics = ["objective", "paid", "included", "base_paid", "priority_paid", "pending"]
    pairs, levels = [], []
    for block, column, span in _blocks(episodes):
        sums = episodes.groupby(["policy", column], observed=True)[metrics].sum()
        counts = episodes[episodes.policy.eq(references[0])].groupby(column, observed=True).size()
        n = len(counts)
        # One time cluster cannot estimate between-cluster variation.
        draws = _draw_counts(n, span, resamples, seed) if n >= 2 else None
        estimates, intervals = {}, {}
        for policy, frame in sums.groupby(level="policy", observed=True):
            cluster = frame.droplevel("policy").loc[counts.index].to_numpy()
            estimates[policy] = cluster.sum(axis=0) / counts.sum()
            if draws is not None:
                intervals[policy] = (draws @ cluster) / (draws @ counts.to_numpy())[:, None]
        for policy, center in estimates.items():
            for ref in (None, *references):
                if ref == policy:
                    continue
                point = center if ref is None else center - estimates[ref]
                lo, hi = np.full((2, len(metrics)), np.nan)
                if draws is not None:
                    boot = intervals[policy]
                    if ref is not None:
                        boot = boot - intervals[ref]
                    lo, hi = np.quantile(boot, (0.025, 0.975), axis=0)
                table = levels if ref is None else pairs
                for i, metric in enumerate(metrics):
                    table.append(
                        {
                            "policy": policy,
                            "reference": ref,
                            "metric": metric,
                            "estimate": point[i],
                            "lower": lo[i],
                            "upper": hi[i],
                            "block": block,
                            "clusters": n,
                            "origins": counts.sum(),
                            "seed": seed,
                            "replicates": resamples if draws is not None else 0,
                        }
                    )
    header = [
        "policy",
        "reference",
        "metric",
        "estimate",
        "lower",
        "upper",
        "block",
        "clusters",
        "origins",
        "seed",
        "replicates",
    ]
    return pd.DataFrame(levels, columns=header), pd.DataFrame(pairs, columns=header)


def _differences(episodes, references):
    components, regimes, quantiles = [], [], []
    grouped = {s: f.set_index("origin").sort_index() for s, f in episodes.groupby("policy")}
    for ref in references:
        base = grouped[ref]
        for policy, f in grouped.items():
            if policy == ref:
                continue
            delta = f[LEVELS] - base[LEVELS]
            r = delta.objective.to_numpy()
            for sign, mask in (("favorevole", r < 0), ("pari", r == 0), ("sfavorevole", r > 0)):
                d = delta.loc[mask]
                components.append(
                    {
                        "policy": policy,
                        "reference": ref,
                        "group": sign,
                        "origins": int(mask.sum()),
                        "fraction": mask.mean(),
                        "delta_objective_given_group": d.objective.mean(),
                        "objective_contribution": d.objective.sum() / len(f),
                        "paid_contribution": d.paid.sum() / len(f),
                        "penalty_contribution": d.penalty.sum() / len(f),
                    }
                )
            for q in (0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1):
                quantiles.append((policy, ref, q, np.quantile(r, q)))
            for key in ["day", *(s for s in f if s.startswith("regime_"))]:
                for group, d in delta.groupby(f[key], observed=True):
                    idx = d.index
                    regimes.append(
                        {
                            "policy": policy,
                            "reference": ref,
                            "axis": key,
                            "group": str(group),
                            "origins": len(d),
                            "sample_fraction": len(d) / len(f),
                            "objective_policy": f.loc[idx, "objective"].mean(),
                            "objective_reference": base.loc[idx, "objective"].mean(),
                            "included_policy": f.loc[idx, "included"].mean(),
                            "included_reference": base.loc[idx, "included"].mean(),
                            **{f"delta_{name}": float(d[name].mean()) for name in LEVELS},
                            "objective_contribution": d.objective.sum() / len(f),
                        }
                    )
    return {
        "contributions": pd.DataFrame(components),
        "regimes": pd.DataFrame(regimes),
        "regret": pd.DataFrame(quantiles, columns=["policy", "reference", "quantile", "regret"]),
    }


def write_analysis(
    source, out, *, reference="rolling_p50", extra_references=(), resamples=RESAMPLES, seed=SEED
):
    """Write all model-conditional estimates for one split, execution rule and M.

    No averaging or reselecting across different M, alphas, splits or environments.
    Only per-policy parameters such as alpha may differ between rows in the input.
    """
    if resamples < 2:
        raise ValueError("Bootstrap requires at least two resamples")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(source) if not isinstance(source, pd.DataFrame) else source
    for name in ("split", "environment", "terminal_m", "terminal_penalty_gwei"):
        if name in frame and frame[name].nunique(dropna=False) != 1:
            raise ValueError(f"Analyse each {name} separately")
    episodes = episode_means(frame, reference)
    references = list(dict.fromkeys([reference, *extra_references]))
    if set(references) - set(episodes.policy):
        raise ValueError("Extra reference absent from this cohort")
    summary, timing = _summaries(episodes)
    ref = summary.loc[summary.policy.eq(reference)].iloc[0]
    for metric in ("objective", "paid"):
        summary[f"{metric}_saving_gwei_per_gas"] = ref[metric] - summary[metric]
        summary[f"{metric}_saving_pct"] = (
            100 * summary[f"{metric}_saving_gwei_per_gas"] / ref[metric] if ref[metric] else np.nan
        )
    levels, paired = _uncertainty(episodes, references, resamples, seed)
    tables = {
        "summary": summary,
        "timing": timing,
        "levels_ci": levels,
        "paired_ci": paired,
        **_differences(episodes, references),
    }
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    _plot(tables, episodes, out, reference)
    return tables


def _plot(tables, episodes, out, ref):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = tables["summary"].set_index("policy")
    policies = [ref, *[p for p in s.index if p != ref]]
    s = s.loc[policies]
    palette = plt.get_cmap("tab20")
    colors = {p: palette(i % 20) for i, p in enumerate(policies)}
    ci = tables["levels_ci"].query("block == 'utc_day'").set_index(["policy", "metric"])
    note = f"Modello di esecuzione condiviso  ·  {int(s.origins.iloc[0]):,} origini"
    note += f"  ·  {int(s.days.iloc[0])} giorni UTC"
    primary = [
        p
        for p in policies
        if p == ref or p in ("bellman_ar", "bellman_sequential") or p.startswith("laurent_")
    ]
    labels = {
        "bellman_ar": "Bellman · AR",
        "bellman_sequential": "Bellman · sequenziale",
        "rolling_p50": "KAIROS rolling + P50",
        "rolling_p25": "KAIROS rolling + P25",
        "rolling_p75": "KAIROS rolling + P75",
        "immediate_p50": "Invio immediato + P50",
        **{
            p: "Laurent adattato · α " + p.split("_")[-1] + "%"
            for p in policies
            if p.startswith("laurent_")
        },
    }
    for filename, title, metric, select in (
        (
            "frontier",
            "Quanto si paga per ottenere l’inclusione entro cinque blocchi?",
            "paid",
            primary,
        ),
        (
            "fee_sensitivity",
            "Sensibilità alla scelta della priority fee",
            "objective",
            [p for p in policies if p.startswith("rolling_") or p == "immediate_p50"],
        ),
    ):
        fig, (ax, stats) = plt.subplots(
            1, 2, figsize=(11.6, 4.7), gridspec_kw={"width_ratios": [1.45, 1]}
        )
        stats.axis("off")
        stats.set_xlim(0, 1)
        stats.set_ylim(0, 1)
        stats.text(0.02, 0.93, "Strategia", weight="bold", fontsize=9)
        stats.text(0.75, 0.93, "Incl. %", weight="bold", fontsize=9, ha="right")
        stats.text(0.98, 0.93, "gwei/gas", weight="bold", fontsize=9, ha="right")
        for i, p in enumerate(select):
            x, y = 100 * s.loc[p, "included"], s.loc[p, metric]
            ix, iy = ci.loc[(p, "included")], ci.loc[(p, metric)]
            ax.hlines(y, 100 * ix.lower, 100 * ix.upper, color=colors[p], lw=1.4)
            ax.vlines(x, iy.lower, iy.upper, color=colors[p], lw=1.4)
            marker = "D" if p == ref else "^" if p.startswith("bellman_") else "o"
            ax.scatter(
                x, y, color=colors[p], edgecolor="black", lw=0.6, s=50, marker=marker, zorder=3
            )
            ypos = 0.84 - i * 0.72 / max(1, len(select) - 1)
            stats.scatter(
                0.035, ypos, color=colors[p], marker=marker, s=32, edgecolor="black", lw=0.5
            )
            stats.text(0.08, ypos, labels.get(p, p), va="center", fontsize=9)
            stats.text(0.75, ypos, f"{x:.2f}", ha="right", va="center", fontsize=9)
            stats.text(0.98, ypos, f"{y:.3f}", ha="right", va="center", fontsize=9)
        ax.set(
            xlabel="Probabilità di inclusione simulata (%)",
            ylabel=("Costo pagato" if metric == "paid" else "Costo obiettivo")
            + " medio su tutte le origini (gwei/gas)",
        )
        ax.grid(alpha=0.22)
        fig.suptitle(title, x=0.06, ha="left", fontsize=15, fontweight="bold")
        fig.text(0.06, 0.89, note, fontsize=9)
        fig.text(
            0.06,
            0.025,
            "Prima inclusione integrata sul mercato osservato. IC marginali 95% per giorno UTC.",
            fontsize=8,
        )
        fig.subplots_adjust(left=0.085, right=0.98, bottom=0.17, top=0.81, wspace=0.16)
        fig.savefig(out / f"{filename}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12, max(4, len(policies) * 0.38 + 2.5)))
    y = np.arange(len(s))
    for ax, cols, parts, colorset in (
        (
            axes[0],
            ["base_paid", "priority_paid", "penalty"],
            ["Base", "Priority", "Penalità"],
            ["#317590", "#e7ac55", "#9d758b"],
        ),
        (
            axes[1],
            ["included", "pending", "never_submitted"],
            ["Inclusa", "Pending", "Mai inviata"],
            ["#39795e", "#d38547", "#9da6b6"],
        ),
    ):
        left = np.zeros(len(s))
        scale = 1 if ax is axes[0] else 100
        for c, label, color in zip(cols, parts, colorset, strict=True):
            values = s[c].to_numpy() * scale
            ax.barh(y, values, left=left, label=label, color=color)
            left += values
        ax.set_yticks(y, policies, fontsize=8)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), frameon=False, ncol=3, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Costo obiettivo medio (gwei/gas)")
    axes[1].set_xlabel("Esito entro la deadline (% di tutte le origini)")
    fig.suptitle(note, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "components.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, max(4, len(s) * 0.35 + 2.5)))
    for ax, event, title in zip(axes, ("submit", "include"), ("Submit", "Inclusione"), strict=True):
        t = (
            tables["timing"]
            .loc[tables["timing"].event.eq(event)]
            .pivot(index="policy", columns="block", values="fraction_all_origins")
            .loc[policies]
        )
        mat = ax.imshow(100 * t, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        ax.set(
            xticks=range(5),
            xticklabels=range(1, 6),
            yticks=y,
            yticklabels=policies,
            xlabel="Blocco dopo il parent",
            title=title,
        )
        ax.tick_params(labelsize=8)
    fig.subplots_adjust(left=0.30, right=0.9, bottom=0.12, top=0.87)
    fig.colorbar(mat, ax=axes, label="% di tutte le origini", fraction=0.035)
    fig.savefig(out / "timing.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, max(4, len(policies) * 0.27 + 2.5)))
    grouped = {p: g.set_index("origin").objective for p, g in episodes.groupby("policy")}
    for p in primary:
        if p == ref:
            continue
        d = np.sort((grouped[p] - grouped[ref]).to_numpy())
        # Keep every named quantile and the extremes while bounding PNG rendering cost.
        i = np.unique(np.linspace(0, len(d) - 1, min(len(d), 2_000)).astype(int))
        ax.step(
            d[i],
            100 * (i + 1) / len(d),
            where="post",
            lw=1.4,
            label=labels.get(p, p),
            color=colors[p],
        )
    ax.axvline(0, color="black", ls=":", lw=1)
    ax.grid(alpha=0.22)
    ax.set(
        xlabel=f"Δ costo obiettivo atteso per origine rispetto a {ref} (gwei/gas)",
        ylabel="Percentuale cumulata di origini",
        title="Distribuzione delle differenze appaiate\n" + note,
    )
    if len(policies) > 1:
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "paired.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def audit_scenarios(replay, out, *, reference="rolling_p50"):
    """Read each already completed sensitivity separately, using its own reference costs."""
    import json

    from matplotlib import pyplot as plt

    replay, out = Path(replay), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for case in ("test", "test_m3", "test_m5", "test_age_reset", "test_shared_rank"):
        folder = replay / case
        if not (folder / "run.json").is_file():
            raise FileNotFoundError(f"Incomplete sensitivity {case}")
        meta = json.loads((folder / "run.json").read_text())
        f = pd.read_parquet(
            folder / "exact.parquet", columns=["policy", *INCLUSION, *COMPONENTS[:3]]
        )
        f["included"] = f[INCLUSION].sum(axis=1)
        f["paid"] = f.base_paid + f.priority_paid
        f["objective"] = f.paid + f.penalty
        stats = f.groupby("policy").agg({"paid": "mean", "objective": "mean", "included": "mean"})
        stats["n"] = f.groupby("policy").size()
        if not stats.n.eq(meta["origins"]).all():
            raise ValueError(f"{case}: incomplete policies")
        if records and meta["parent_height_sha256"] != records[0]["parent_height_sha256"].iloc[0]:
            raise ValueError(f"{case}: different origins across sensitivity runs")
        for name in ("paid", "objective", "included"):
            stats["delta_" + name] = stats[name] - stats.loc[reference, name]
        records.append(
            stats.reset_index().assign(
                scenario=case,
                M_gwei=meta["M_wei"] / 1e9,
                parent_height_sha256=meta["parent_height_sha256"],
            )
        )
    scores = pd.concat(records, ignore_index=True)
    scores.to_csv(out / "sensitivities.csv", index=False)
    subset = scores.loc[scores.scenario.isin(["test_m3", "test", "test_m5"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for p in (reference, "bellman_ar", "bellman_sequential", "immediate_p50"):
        g = subset.loc[subset.policy.eq(p)].sort_values("M_gwei")
        if len(g) != 3:
            raise ValueError(f"{p}: missing M sensitivity")
        for i, metric in enumerate(["objective", "included"]):
            axes[i].plot(g.M_gwei, (100 if i == 1 else 1) * g[metric], "o-", label=p)
    for ax, label in zip(
        axes, ("Costo obiettivo (gwei/gas)", "Inclusione entro la deadline (%)"), strict=True
    ):
        ax.set(xlabel="Penalità terminale M (gwei/gas)", ylabel=label)
        ax.grid(alpha=0.22)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Sensibilità alla penalità · stesse origini, offerte ricalcolate")
    fig.tight_layout()
    fig.savefig(out / "M_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return scores


def combined_frontier(replay, out):
    """Fixed Bellman 3/4/5σ bids, fixed LBF alphas at the primary cap, on the same origins."""
    import json

    from matplotlib import pyplot as plt

    replay, out = Path(replay), Path(out)
    reference = "rolling_p50"
    primary = ["bellman_ar", "bellman_sequential"]
    alphas = [f"laurent_{a}" for a in (80, 90, 95, 99)]
    episodes, metadata = [], {}
    for case, multiple in (("test", 4), ("test_m3", 3), ("test_m5", 5)):
        names = [reference, *primary, *alphas] if multiple == 4 else primary
        exact = pd.read_parquet(replay / case / "exact.parquet", filters=[("policy", "in", names)])
        if set(exact.policy) != set(names):
            raise ValueError(f"{case}: missing preset frontier policy")
        meta = json.loads((replay / case / "run.json").read_text())
        if case == "test":
            heights = meta["parent_height_sha256"]
            base_keys = exact.loc[exact.policy.eq(reference), "origin"].sort_values().to_numpy()
        if heights != meta["parent_height_sha256"]:
            raise ValueError("M sensitivity covers different market paths")
        for p in names:
            keys = exact.loc[exact.policy.eq(p), "origin"].sort_values().to_numpy()
            if not np.array_equal(keys, base_keys):
                raise ValueError(f"{case}: different decision origins")
        f = episode_means(exact, names[0])
        f["policy"] = f.policy.replace({p: f"{p}_m{multiple}" for p in primary})
        for p in names:
            key = f"{p}_m{multiple}" if p in primary else p
            metadata[key] = {
                "family": p,
                "M_sigma": multiple,
                "M_gwei": meta["M_wei"] / 1e9,
                "alpha": int(p.split("_")[-1]) / 100 if p in alphas else None,
            }
        episodes.append(f)
    frame = pd.concat(episodes, ignore_index=True)
    daily, _ = _uncertainty(
        frame.drop(columns=["hour", "hours3"], errors="ignore"), [reference], RESAMPLES, SEED
    )
    ci = daily.loc[daily.block.eq("utc_day")].set_index(["policy", "metric"])
    order = [reference, *[f"{p}_m{k}" for p in primary for k in (3, 4, 5)], *alphas]
    records = []
    for key in order:
        inc, paid = ci.loc[(key, "included")], ci.loc[(key, "paid")]
        records.append(
            dict(
                policy=key,
                **metadata[key],
                included=inc.estimate,
                included_lower=inc.lower,
                included_upper=inc.upper,
                paid=paid.estimate,
                paid_lower=paid.lower,
                paid_upper=paid.upper,
                origins=paid.origins,
                days=paid.clusters,
                seed=SEED,
                resamples=RESAMPLES,
            )
        )
    table = pd.DataFrame(records)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "frontier_all_M.csv", index=False)
    fig, (ax, stats) = plt.subplots(
        1, 2, figsize=(14, 5.7), gridspec_kw={"width_ratios": [1.0, 1.4]}
    )
    stats.set(xlim=(0, 1), ylim=(0, 1))
    stats.axis("off")
    for x, label, align in (
        (0.035, "Configurazione", "left"),
        (0.64, "Inclusione % [IC 95%]", "right"),
        (0.99, "Costo gwei/gas [IC 95%]", "right"),
    ):
        stats.text(x, 0.98, label, ha=align, fontsize=9, weight="bold")
    palette = {"rolling_p50": "#344d75", "bellman_ar": "#197962", "bellman_sequential": "#d06c21"}
    for i, r in enumerate(table.itertuples()):
        sigma = r.M_sigma
        if r.family in primary:
            family = "AR" if r.family == "bellman_ar" else "seq."
            label = f"Bellman {family} · {sigma}σ"
            marker = ("s", "^", "D")[sigma - 3]
        elif r.family == reference:
            label, marker = "Rolling + P50", "*"
        else:
            label, marker = f"Laurent · α {r.alpha:.2f}", "o"
        color = palette.get(r.family, "#7263a1")
        ax.hlines(
            r.paid, 100 * r.included_lower, 100 * r.included_upper, color=color, lw=1.2, alpha=0.8
        )
        ax.vlines(100 * r.included, r.paid_lower, r.paid_upper, color=color, lw=1.2, alpha=0.8)
        ax.plot(
            100 * r.included, r.paid, marker=marker, mec=color, mfc="none", ms=8, mew=1.3, ls=""
        )
        y = 0.9 - i * 0.8 / (len(table) - 1)
        stats.plot(0.015, y, marker=marker, mec=color, mfc="none", ms=6, ls="")
        stats.text(0.035, y, label, va="center", fontsize=9)
        stats.text(
            0.64,
            y,
            f"{100 * r.included:.2f} [{100 * r.included_lower:.2f}, {100 * r.included_upper:.2f}]",
            ha="right",
            va="center",
            fontsize=9,
        )
        stats.text(
            0.99,
            y,
            f"{r.paid:.5f} [{r.paid_lower:.5f}, {r.paid_upper:.5f}]",
            ha="right",
            va="center",
            fontsize=9,
        )
    ax.set(
        xlabel="Probabilità di inclusione simulata (%)",
        ylabel="Costo pagato su tutte le origini (gwei/gas)",
    )
    ax.grid(alpha=0.22)
    fig.suptitle(
        "Frontiera costo–inclusione per penalità M e target α",
        x=0.06,
        ha="left",
        weight="bold",
        fontsize=16,
    )
    fig.text(
        0.06,
        0.905,
        "Configurazioni fissate prima del replay. "
        "Il limite di offerta di Laurent e rolling è quello primario (4σ).",
        fontsize=10,
    )
    fig.text(
        0.06,
        0.04,
        "Stesso valutatore di esecuzione. IC marginali da due giorni UTC. "
        "Punti sovrapposti sono riportati separatamente in tabella.",
        fontsize=8,
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.81, bottom=0.15, wspace=0.12)
    fig.savefig(out / "frontier_all_M.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return table


def audit_crn(exact_path, crn_path, out, *, reference="rolling_p50"):
    """Summarize paired sampled outcomes and MC error conditional on fixed market paths."""
    out = Path(out)
    exact = pd.read_parquet(exact_path, columns=["policy", "origin", *INCLUSION, *COMPONENTS[:3]])
    exact["included"] = exact[INCLUSION].sum(axis=1)
    exact["paid"] = exact.base_paid + exact.priority_paid
    exact["objective"] = exact.paid + exact.penalty

    def sampled(name):
        cols = ["origin", "draw", "policy", "include_step", "base_paid", "priority_paid", "penalty"]
        f = pd.read_parquet(crn_path, columns=cols, filters=[("policy", "==", name)])
        if f.duplicated(["origin", "draw"]).any() or f["policy"].ne(name).any():
            raise ValueError(f"{name}: invalid CRN keys")
        f["paid"] = f.base_paid + f.priority_paid
        f["objective"] = f.paid + f.penalty
        f["included"] = f.include_step.notna().astype(float)
        return f.set_index(["origin", "draw"]).sort_index()

    base = sampled(reference)
    metrics = ["objective", "paid", "included"]
    means = exact.groupby("policy")[metrics].mean()
    diagnostics, outcomes = [], []
    for name in means.index:
        f = base if name == reference else sampled(name)
        if not f.index.equals(base.index) or len(exact.loc[exact.policy.eq(name)]) != len(
            f.index.unique("origin")
        ):
            raise ValueError(f"{name}: different common market replicates")
        delta = f[metrics] - base[metrics]
        per_draw = delta.groupby(level="draw").mean()
        center = means.loc[name] - means.loc[reference]
        for col in metrics:
            diagnostics.append(
                dict(
                    policy=name,
                    reference=reference,
                    metric=col,
                    exact_delta=center[col],
                    crn_delta=per_draw[col].mean(),
                    error=per_draw[col].mean() - center[col],
                    mc_se=per_draw[col].sem(),
                    draws=len(per_draw),
                    origins=f.index.get_level_values("origin").nunique(),
                )
            )
        d = delta.objective.to_numpy()
        for sign, mask in (("favorevole", d < 0), ("pari", d == 0), ("sfavorevole", d > 0)):
            outcomes.append(
                dict(
                    policy=name,
                    reference=reference,
                    group=sign,
                    fraction=mask.mean(),
                    contribution=d[mask].sum() / len(d),
                    observations=len(d),
                )
            )
    diagnostics, outcomes = pd.DataFrame(diagnostics), pd.DataFrame(outcomes)
    diagnostics.to_csv(out / "crn_check.csv", index=False)
    outcomes.to_csv(out / "crn_contributions.csv", index=False)
    return diagnostics, outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", default="rolling_p50")
    parser.add_argument("--extra-reference", action="append", default=[])
    args = parser.parse_args()
    write_analysis(
        args.source, args.out, reference=args.reference, extra_references=args.extra_reference
    )


if __name__ == "__main__":
    main()
