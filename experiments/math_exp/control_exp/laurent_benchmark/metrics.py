"""Validation-only LBF matching and paired counterfactual costs per historical decision origin."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..end_to_end.metrics import GAS, RESAMPLES, SEED
from ..end_to_end.study import ALPHAS, INC, MAIN, matching_rule
from ..mempool_audit import sha256
from ..stopping_metrics import _draw_counts

STUDY = Path("outputs/control_exp/laurent_benchmark")
LBF = [f"laurent_{round(100 * alpha)}" for alpha in ALPHAS]
CAL = [name.replace("laurent_", "laurent_cal_") for name in LBF]
FAMILIES = {"raw": LBF, "cal": CAL}
COSTS = ["paid", "inclusion", "objective", "base_paid", "priority_paid", "pending", "no_submit"]
BOOT = [*COSTS, "paid_if_included"]
META = ["origin", "day", "cutoff_ms", "regime_fullness", "regime_base"]
FRONT = ["rolling_p50", *LBF, *CAL, *(f"{p}_m{s}" for p in MAIN for s in (3, 4, 5))]


def select(validation, *, families=FAMILIES):
    """Reuse the original bracket, now independently for each evaluator and each Bellman M."""
    records = []
    for scenario, group in validation.groupby("scenario", observed=True):
        for family, members in families.items():
            reference = group[group.policy.isin(members)]
            if set(reference.policy) != set(members):
                raise ValueError(f"Missing prescribed alpha in {scenario}/{family}")
            for sigma in (3, 4, 5):
                models = group[group.policy.isin(MAIN) & group.sigma.eq(sigma)]
                sample = pd.concat([models, reference])
                keys = sample.groupby("policy", observed=True).origin.apply(
                    lambda v: tuple(sorted(v))
                )
                if len(keys) != len(MAIN) + len(members) or keys.nunique() != 1:
                    raise ValueError("Unpaired validation origins")
                for r in matching_rule(sample):
                    rates = r.pop("validation_laurent")
                    nearest = min(
                        members, key=lambda p: (abs(rates[p] - r["validation_target"]), p)
                    )
                    records.append(
                        {
                            **r,
                            "scenario": str(scenario),
                            "family": family,
                            "sigma": sigma,
                            "nearest": nearest,
                            "origins": len(keys.iloc[0]),
                            "min_lbf": min(rates.values()),
                            "max_lbf": max(rates.values()),
                            "rates": rates,
                        }
                    )
    return records


def keyed(frame):
    """Validate terminal accounts and verify all trajectories share the same historical tape."""
    x = frame.copy()
    x["key"] = x.policy.astype(str)
    model = x.policy.isin(MAIN)
    x.loc[model, "key"] += "_m" + x.loc[model, "sigma"].astype(int).astype(str)
    if x.duplicated(["key", "origin"]).any() or not (set(FRONT) - set(CAL)).issubset(x.key):
        raise ValueError("Repeated or incomplete policy panel")
    meta = x[META].drop_duplicates()
    if meta.origin.duplicated().any() or not x.groupby("key").size().eq(len(meta)).all():
        raise ValueError("Origins or their regimes differ across policies")
    if not np.allclose(x[INC].sum(axis=1), x.inclusion, rtol=0, atol=1e-12):
        raise ValueError("First-hit masses do not sum to reliability")
    if not np.allclose(x.pending + x.no_submit + x.inclusion, 1, atol=1e-12, rtol=0):
        raise ValueError("Invalid terminal masses")
    if not np.allclose(x.base_paid + x.priority_paid, x.paid, rtol=0, atol=1e-12):
        raise ValueError("Invalid payment")
    if not np.allclose(x.paid + x.penalty_common, x.objective, rtol=0, atol=1e-12):
        raise ValueError("Expected common-M objective")
    x["submission_mass"] = np.where(x.no_submit.eq(1), 0.0, x.submit_step)
    x["inclusion_mass_steps"] = x[INC].to_numpy() @ np.arange(1, 6)
    return x


def summaries(x, keys, rules=()):
    cols = [
        *COSTS,
        "penalty_common",
        "objective_policy_M",
        "submission_mass",
        "inclusion_mass_steps",
        "latency_sec_numerator",
        "submit_to_inclusion_sec_numerator",
        "submit_seconds",
        *INC,
    ]
    g = x.groupby(keys, observed=True)
    s = g[cols].mean()
    s["n"] = g.size()
    s = s.reset_index()
    strata = [k for k in keys if k != "key"]
    mixes = []
    for r in rules:
        if r["left"] is None:
            continue
        left = s[s.key.eq(r["left"])].sort_values(strata or ["key"]).reset_index(drop=True)
        right = s[s.key.eq(r["right"])].sort_values(strata or ["key"]).reset_index(drop=True)
        if not left[[*strata, "n"]].equals(right[[*strata, "n"]]):
            raise ValueError("Mixture weights require paired origin strata")
        mix = left.copy()
        mix[cols] = left[cols] * (1 - r["right_weight"]) + right[cols] * r["right_weight"]
        mix["key"] = f"mixture_{r['family']}_for_{r['model']}_m{r['sigma']}"
        mixes.append(mix)
    s = pd.concat([s, *mixes], ignore_index=True)
    s["n_included_mass"] = s.n * s.inclusion
    s["n_submitted"] = s.n * (1 - s.no_submit)
    s["paid_if_included"] = s.paid / s.inclusion.replace(0, np.nan)
    s["paid_eth_per_origin"] = s.paid * GAS / 1e9
    s["paid_eth_if_included"] = s.paid_if_included * GAS / 1e9
    s["total_paid_eth"] = s.paid_eth_per_origin * s.n
    s["step_submit_if_submitted"] = s.submission_mass / (1 - s.no_submit).replace(0, np.nan)
    s["step_include_if_included"] = s.inclusion_mass_steps / s.inclusion.replace(0, np.nan)
    s["seconds_include_if_included"] = s.latency_sec_numerator / s.inclusion.replace(0, np.nan)
    s["seconds_submit_to_include_if_included"] = (
        s.submit_to_inclusion_sec_numerator / s.inclusion.replace(0, np.nan)
    )
    return s


def estimands(values):
    """Append conditional cost as the ratio of pooled payment and pooled inclusion mass."""
    p = values[..., 1]
    conditional = np.divide(values[..., 0], p, out=np.full_like(p, np.nan), where=p > 0)
    return np.concatenate([values, conditional[..., None]], axis=-1)


def paired_bootstrap(x, rules, block):
    """Draw common UTC clusters for all policies; carry unequal cluster sizes into each draw."""
    bucket = x.cutoff_ms // (86_400_000 if block == "day" else 3_600_000)
    groups = x.groupby(["key", bucket.rename("bucket")], observed=True)
    sums = groups[COSTS].sum()
    counts = groups.size().unstack()
    if counts.isna().any().any() or counts.nunique(axis=0).ne(1).any():
        raise ValueError("Policies do not cover the same time blocks")
    sizes = counts.iloc[0].to_numpy()
    draws = _draw_counts(len(sizes), 1, RESAMPLES, SEED) if len(sizes) > 1 else None
    samples, means = {}, {}
    for key in counts.index:
        a = sums.loc[key].loc[counts.columns].to_numpy()
        means[key] = a.sum(axis=0) / sizes.sum()
        samples[key] = (draws @ a) / (draws @ sizes)[:, None] if draws is not None else None
    pairs = list(combinations([p for p in FRONT if p in means], 2))
    controls = [
        ("bellman_ar_m4", "bellman_ar_hold_opening"),
        ("bellman_ar_hold_opening", "immediate_p50"),
        ("immediate_p50", "rolling_p50"),
        ("rolling_origin_p50", "rolling_p50"),
        ("immediate_p50", "rolling_origin_p50"),
        *(("bellman_ar_hold_opening", b) for b in [*LBF, *CAL]),
    ]
    pairs.extend((a, b) for a, b in controls if a in means and b in means)
    for rule in rules:
        if rule["left"] is None:
            continue
        model = f"{rule['model']}_m{rule['sigma']}"
        name = f"mixture_{rule['family']}_for_{model}"
        a, b, w = rule["left"], rule["right"], rule["right_weight"]
        means[name] = (1 - w) * means[a] + w * means[b]
        samples[name] = None if draws is None else (1 - w) * samples[a] + w * samples[b]
        pairs.append((model, name))
    # For family pairs report Bellman minus LBF/rolling and sequential minus AR.
    pairs = [
        (b, a)
        if (b.startswith("bellman_") and a in ["rolling_p50", *LBF, *CAL])
        or (b.startswith("bellman_sequential_m") and a.startswith("bellman_ar_m"))
        else (a, b)
        for a, b in pairs
    ]
    records = []
    for a, b in [*((p, None) for p in means), *dict.fromkeys(pairs)]:
        center = estimands(means[a])
        if b is not None:
            center -= estimands(means[b])
        if draws is None:
            lo, hi = np.full((2, len(BOOT)), np.nan)
        else:
            reps = estimands(samples[a])
            if b is not None:
                reps -= estimands(samples[b])
            # An entirely unsubmitted policy has no conditional cost.
            defined = np.isfinite(reps).all(axis=0)
            lo, hi = np.full((2, len(BOOT)), np.nan)
            if defined.any():
                lo[defined], hi[defined] = np.quantile(reps[:, defined], [0.025, 0.975], axis=0)
        for i, metric in enumerate(BOOT):
            records.append(
                dict(
                    policy=a,
                    reference=b,
                    metric=metric,
                    estimate=center[i],
                    lower=lo[i],
                    upper=hi[i],
                    block=block,
                    clusters=len(sizes),
                    origins=int(sizes.sum()),
                    resamples=RESAMPLES if draws is not None else 0,
                    seed=SEED,
                )
            )
    return pd.DataFrame(records)


def frontier(intervals, path):
    import matplotlib.pyplot as plt

    s = intervals.query("scenario == 'primary' and block == 'day' and reference.isnull()")
    s = s.set_index(["policy", "metric"]).sort_index()
    fig, (ax, table) = plt.subplots(1, 2, figsize=(12.8, 6.0), width_ratios=(1.15, 1))
    colors = {
        "LBF": "#80529e",
        "Calibrato": "#106785",
        "AR": "#157759",
        "Sequenziale": "#c05519",
        "Rolling": "#345b90",
    }
    table.set_axis_off()
    for x, header in ((0.0, "Strategia"), (0.63, "Incl. (%)"), (0.98, "Pagato¹")):
        table.text(
            x,
            0.98,
            header,
            ha="left" if x == 0 else "right",
            va="top",
            transform=table.transAxes,
            weight="bold",
            fontsize=10,
        )
    for members, color in [(LBF, colors["LBF"]), (CAL, colors["Calibrato"])]:
        ax.plot(
            [100 * s.loc[(k, "inclusion"), "estimate"] for k in members],
            [s.loc[(k, "paid"), "estimate"] for k in members],
            c=color,
            alpha=0.45,
            linewidth=0.9,
            linestyle="--",
        )
    for i, key in enumerate(FRONT):
        if key in CAL:
            family, marker, label = "Calibrato", "D", "LBF calibrato  α = 0," + key[-2:]
        elif key in LBF:
            family, marker, label = "LBF", "o", "LBF  α = 0," + key[-2:]
        elif key == "rolling_p50":
            family, marker, label = "Rolling", "*", "KAIROS rolling + P50"
        else:
            family = "AR" if "_ar_" in key else "Sequenziale"
            marker, label = ("^" if family == "AR" else "s"), f"{family}   M = μ + {key[-1]}σ"
        inc, fee = s.loc[(key, "inclusion")], s.loc[(key, "paid")]
        color = colors[family]
        ax.hlines(fee.estimate, 100 * inc.lower, 100 * inc.upper, color=color, alpha=0.7)
        ax.vlines(100 * inc.estimate, fee.lower, fee.upper, color=color, alpha=0.7)
        ax.scatter(
            100 * inc.estimate,
            fee.estimate,
            s=52,
            c=color,
            marker=marker,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )
        y = 0.90 - i * 0.062
        table.text(0, y, label, color=color, va="center", transform=table.transAxes, fontsize=9)
        for x, v in ((0.63, f"{100 * inc.estimate:.2f}"), (0.98, f"{fee.estimate:.4f}")):
            table.text(x, y, v, ha="right", va="center", transform=table.transAxes, fontsize=9)
    for family, marker in [("raw", "o"), ("cal", "D")]:
        key = f"mixture_{family}_for_bellman_ar_m4"
        if (key, "inclusion") not in s.index:
            continue
        inc, fee = s.loc[(key, "inclusion")], s.loc[(key, "paid")]
        ax.hlines(fee.estimate, 100 * inc.lower, 100 * inc.upper, color="#242424", lw=1.5)
        ax.vlines(100 * inc.estimate, fee.lower, fee.upper, color="#242424", lw=1.5)
        ax.scatter(
            100 * inc.estimate,
            fee.estimate,
            s=80,
            marker=marker,
            edgecolor="#242424",
            facecolor="white",
            zorder=4,
            label=f"Miscela LBF {family}, target AR 4σ",
        )
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize=8)
    ax.set_xlabel("Probabilità simulata di inclusione entro 5 blocchi (%)")
    ax.set_ylabel("Pagamento atteso per origine (gwei/gas)")
    ax.grid(alpha=0.22)
    fig.suptitle(
        "Costo e affidabilità sul replay del 20–21 luglio 2026",
        x=0.055,
        ha="left",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.055,
        0.065,
        "IC marginali al 95% da bootstrap dei due giorni UTC. "
        "I punti sovrapposti compaiono separatamente in tabella.",
        fontsize=9,
    )
    fig.text(
        0.055,
        0.026,
        "¹ Base + priority fee medie su tutte le origini, incluse le "
        "transazioni rimaste pending. Valutatore esterno primario.",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.085, right=0.97, top=0.86, bottom=0.22, wspace=0.23)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def matched_scenarios(intervals, path):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    reference = "mixture_cal_for_bellman_ar_m4"
    values = intervals[
        intervals.policy.eq("bellman_ar_m4")
        & intervals.reference.eq(reference)
        & intervals.block.eq("day")
    ].set_index(["scenario", "metric"])
    names = {
        "frozen": "Valutatore storico",
        "age_reset": "Età riavviata al rialzo",
        "slot": "Inclusione nello slot potenziale",
    }
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.8, 4.2))
    styles = [
        ("paid", 1, 5, "Δ pagamento (gwei/gas)", "#534079"),
        ("inclusion", 100, 3, "Δ inclusione (punti percentuali)", "#11697c"),
    ]

    def signed(value, precision):
        return f"{value:+.{precision}f}".replace("-", "−").replace(".", ",")

    for ax, (metric, scale, digits, xlabel, color) in zip(axes, styles, strict=True):
        ax.axvline(0, color="#4d5960", ls="--", lw=1.1)
        for i, scenario in enumerate(names):
            r = values.loc[scenario, metric]
            estimate, lo, hi = scale * r[["estimate", "lower", "upper"]].astype(float)
            ax.errorbar(
                estimate,
                i,
                xerr=[[estimate - lo], [hi - estimate]],
                fmt="o",
                color=color,
                markersize=4,
                capsize=4,
                linewidth=1.6,
            )
            label = f"{signed(estimate, digits)}   [{signed(lo, digits)}; {signed(hi, digits)}]"
            ax.text(
                0.02,
                i + 0.22,
                label,
                fontsize=8.5,
                color=color,
                transform=ax.get_yaxis_transform(),
                va="center",
            )
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.set_xlabel(xlabel)
        ax.set_yticks(range(len(names)), labels=list(names.values()))
        ax.set_ylim(len(names) - 0.45, -0.38)
        ax.margins(x=0.12)
        ax.grid(axis="x", alpha=0.13)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle(
        "Pagamento e inclusione nelle tre miscele scelte in validation",
        x=0.03,
        y=0.96,
        ha="left",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.03,
        0.835,
        "Differenza fra Bellman AR a 4σ e Laurent calibrato. "
        "I pesi di ciascuna miscela sono fissati sul 19 luglio.",
        fontsize=10,
    )
    fig.text(
        0.03,
        0.045,
        "Replay del 20–21 luglio 2026. Stima e IC appaiato al 95% da bootstrap "
        "dei due giorni UTC. Ogni intervallo è condizionato al valutatore.",
        fontsize=8.8,
    )
    fig.subplots_adjust(left=0.245, right=0.98, bottom=0.22, top=0.74, wspace=0.17)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def run(stage, root=STUDY):
    start = perf_counter()
    out, inputs = root / "metrics", root / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    selection = out / (
        "validation_matching_raw.json" if stage == "test-raw" else "validation_matching.json"
    )
    if stage in ("freeze", "freeze-raw"):
        validation = inputs / "validation.parquet"
        rules = select(
            pd.read_parquet(validation, columns=["origin", "policy", "sigma", "scenario", *INC]),
            families=FAMILIES if stage == "freeze" else {"raw": LBF},
        )
        raw_selection = out / "validation_matching_raw.json"
        if stage == "freeze-raw":
            selection = raw_selection
        elif (
            raw_selection.exists()
            and [r for r in rules if r["family"] == "raw"]
            != json.loads(raw_selection.read_text())["rules"]
        ):
            raise ValueError("Raw weights changed since their validation freeze")
        payload = {"validation_sha256": sha256(validation), "rules": rules}
        selection.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        return
    if stage == "pilot":
        rules = []
    else:
        freeze = json.loads(selection.read_text())
        validation = inputs / "validation.parquet"
        if freeze["validation_sha256"] != sha256(validation):
            # A combined parquet may add calibrated bids after the raw-only freeze.
            if (
                stage != "test-raw"
                or select(
                    pd.read_parquet(
                        validation, columns=["origin", "policy", "sigma", "scenario", *INC]
                    ),
                    families={"raw": LBF},
                )
                != freeze["rules"]
            ):
                raise ValueError("Validation changed after matching freeze")
        rules = freeze["rules"]
    source = inputs / f"{stage.removesuffix('-raw')}.parquet"
    summaries_all, uncertainty, regimes, daily = [], [], [], []
    scenarios = sorted(pd.read_parquet(source, columns=["scenario"]).scenario.unique())
    for sc in scenarios:
        raw = pd.read_parquet(source, filters=[("scenario", "==", sc)])
        if stage == "test-raw":
            raw = raw[~raw.policy.isin(CAL)]
        x = keyed(raw)
        selected_rules = [r for r in rules if r["scenario"] == sc]
        summaries_all.append(summaries(x, ["key"], selected_rules).assign(scenario=sc))
        daily.append(summaries(x, ["day", "key"], selected_rules).assign(scenario=sc))
        for axis in ("regime_fullness", "regime_base"):
            r = summaries(x, [axis, "key"], selected_rules).rename(columns={axis: "regime"})
            regimes.append(r.assign(axis=axis, scenario=sc))
        for block in ("day", "hour"):
            band = paired_bootstrap(x, selected_rules, block)
            uncertainty.append(band.assign(scenario=sc))
    bands = pd.concat(uncertainty, ignore_index=True)
    target = out / stage
    target.mkdir(exist_ok=True)
    for name, tables in (("summary", summaries_all), ("regimes", regimes), ("daily", daily)):
        pd.concat(tables, ignore_index=True).to_csv(target / f"{name}.csv", index=False)
    bands.to_csv(target / "paired_levels.csv", index=False)
    if rules:
        matched = []
        for r in rules:
            own = f"{r['model']}_m{r['sigma']}"
            comparator = r["nearest"] if r["left"] is None else f"mixture_{r['family']}_for_{own}"
            selected = bands[
                (bands.scenario == r["scenario"])
                & (bands.policy == own)
                & (bands.reference == comparator)
            ].copy()
            if selected.empty:
                raise ValueError(f"Missing pre-selected contrast: {own}/{comparator}")
            selected["family"] = r["family"]
            selected["status"] = (
                "no_validation_bracket" if r["left"] is None else "matched_validation"
            )
            selected["validation_target"] = r["validation_target"]
            selected["validation_min"] = r["min_lbf"]
            selected["validation_max"] = r["max_lbf"]
            matched.append(selected)
        pd.concat(matched, ignore_index=True).to_csv(target / "matching.csv", index=False)
    if stage == "test":
        frontier(bands, target / "frontier.png")
        matched_scenarios(bands, target / "matched_scenarios.png")
    receipt = {
        "source_sha256": sha256(source),
        "scenarios": scenarios,
        "selected_from": "validation" if stage != "pilot" else None,
        "time_seconds": perf_counter() - start,
        "seed": SEED,
        "resamples": RESAMPLES,
    }
    (target / "run.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("pilot", "freeze-raw", "freeze", "validation", "test-raw", "test")
    )
    run(parser.parse_args().stage)
