"""Freeze validation-only matches, then compare paired sums on whole 3 h UTC blocks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..full_control.analysis import match

RAMPS = ("rise_30_300m", "rise_3_30m", "rise_10_100m")
ROLL = "rolling_p50"
LEARNED = ("B", "C", "D")
PAIRS = (("B", "A"), ("C", "A"), ("D", "A"), ("C", "B"), ("D", "C"))
STRATA = ("day", "band", "regime_base", "regime_fullness")
IDENTITY = ["origin", "cutoff_ms", *STRATA]
FIELDS = [
    "paid",
    "inclusion",
    "mass_steps",
    "objective",
    "penalty",
    "base_paid",
    "priority_paid",
    "no_submit",
    "pending",
    "replacement_mass",
    "attempt_mass",
    "unsupported_attempt_mass",
    "post_raise_attempt_mass",
    "blocks_to_inclusion_or_deadline",
]


def roster(cfg):
    full = max(cfg["days"])
    for arm in (ROLL, *RAMPS, "BK"):
        yield arm, "M4", full, cfg["seeds"][0] if arm == "BK" else 0
    for level in cfg["levels"]:
        yield "A", level, full, 0
        for arm in LEARNED:
            for days in cfg["days"] if level == "M4" else [full]:
                for seed in cfg["seeds"]:
                    yield arm, level, days, seed


def _stats(totals):
    # The last column is the number of origins. Divide after pooling, also on each draw.
    n = totals[..., -1]
    result = {k: totals[..., j] / n for j, k in enumerate(FIELDS)}
    for numerator, denominator, label in [
        ("paid", "inclusion", "paid_if_included"),
        ("mass_steps", "inclusion", "blocks_if_included"),
        ("base_paid", "inclusion", "base_if_included"),
        ("priority_paid", "inclusion", "tip_if_included"),
        ("unsupported_attempt_mass", "attempt_mass", "unsupported_fraction"),
        ("post_raise_attempt_mass", "attempt_mass", "post_raise_fraction"),
    ]:
        den = result[denominator]
        result[label] = np.divide(
            result[numerator], den, out=np.full_like(den, np.nan), where=den > 0
        )
    return result


def _summary(sums):
    return dict(
        n=int(sums[-1]), included_mass=sums[1], **{k: float(v) for k, v in _stats(sums).items()}
    )


def collect(cfg, split, scenario, rows, regimes, cohort=None):
    """Keep only additive block totals in memory between policies."""
    folder = Path(cfg["out"]) / "episodes" / split
    expected = cfg["split"]["counts"][1 if split == "validation" else 2]
    width = cfg["bootstrap"]["hours"] * 3_600_000
    blocks = {}
    for arm, level, days, seed in roster(cfg):
        key = f"{arm}__{level}__{days}__{seed}"
        frame = pd.read_parquet(
            folder / f"{key}__{scenario}.parquet", columns=IDENTITY + ["M_wei", *FIELDS]
        )
        if cohort is None:
            cohort = frame[IDENTITY]
            if (
                len(cohort) != expected
                or not (np.diff(cohort.origin) > 0).all()
                or not (np.diff(cohort.cutoff_ms) > 0).all()
                or cohort.isna().any().any()
            ):
                raise ValueError("Invalid origin sequence")
        if not cohort.equals(frame[IDENTITY]):
            raise ValueError(f"{key}: unpaired origins, cutoffs or regimes")
        m = cfg["levels"][level]
        np.testing.assert_array_equal(frame.M_wei, m)
        np.testing.assert_allclose(frame.inclusion + frame.no_submit + frame.pending, 1, atol=1e-12)
        np.testing.assert_allclose(frame.penalty, (1 - frame.inclusion) * m / 1e9, atol=1e-12)
        np.testing.assert_allclose(frame.paid + frame.penalty, frame.objective, atol=1e-12)
        stats = frame[FIELDS].assign(n=1)
        if not np.isfinite(stats.to_numpy()).all():
            raise ValueError(f"{key}: nonfinite episode")
        meta = dict(
            split=split, scenario=scenario, policy=arm, level=level, M_wei=m, days=days, seed=seed
        )
        rows.append(dict(**meta, **_summary(stats.sum().to_numpy())))
        blocks[key] = stats.groupby(frame.cutoff_ms // width * width).sum()
        if split == "test" and level == "M4":
            for field in STRATA:
                for value, sums in stats.groupby(frame[field], observed=True).sum().iterrows():
                    regimes.append(
                        dict(**meta, stratum=field, value=value, **_summary(sums.to_numpy()))
                    )
    return cohort, blocks


def contrasts(cfg):
    """Policy minus comparator. In matching, vary only the indicated validation family."""
    full = max(cfg["days"])
    for seed in cfg["seeds"]:
        for a, b in PAIRS:
            for level in cfg["levels"]:
                for days in cfg["days"] if level == "M4" else [full]:
                    left = f"{a}__{level}__{days}__{seed}"
                    right = (
                        f"A__{level}__{full}__0" if b == "A" else f"{b}__{level}__{days}__{seed}"
                    )
                    meta = dict(policy=a, comparator=b, level=level, days=days, seed=seed)
                    yield meta, left, right, None
                    if level == "M4" and days == full:
                        others = sorted(
                            f"{a}__{m}__{full}__{seed}" for m in cfg["levels"] if m != level
                        )
                        yield meta, left, right, [left, *others]
    bellman = f"A__M4__{full}__0"
    main = cfg["seeds"][0]
    yield (
        dict(policy="BK", comparator="A", level="M4", days=full, seed=main),
        f"BK__M4__{full}__{main}",
        bellman,
        None,
    )
    for arm in (ROLL, *RAMPS):
        meta = dict(policy="A", comparator=arm, level="M4", days=full, seed=0)
        right = f"{arm}__M4__{full}__0"
        yield meta, bellman, right, None
        if arm in (ROLL, RAMPS[0]):
            members = [right] if arm == ROLL else [f"{r}__M4__{full}__0" for r in RAMPS]
            yield meta, bellman, right, members


def freeze(cfg, validation):
    values = {k: float(v.inclusion.sum() / v.n.sum()) for k, v in validation.items()}
    rules = []
    for meta, left, right, members in contrasts(cfg):
        if members:
            side = "left" if members[0] == left else "right"
            target = values[right if side == "left" else left]
            rules.append(
                dict(
                    **meta,
                    mix_side=side,
                    target=target,
                    available={k: values[k] for k in members},
                    **match(values, target, members),
                )
            )
    return rules


def draws(index, cfg):
    dates = pd.to_datetime(index, unit="ms", utc=True).strftime("%Y-%m-%d")
    days, idx = np.unique(dates, return_inverse=True)
    n = len(index)
    settings = cfg["bootstrap"]
    boot = np.random.default_rng(settings["seed"]).multinomial(
        n, np.full(n, 1 / n), size=settings["replicates"]
    )
    return days, np.vstack([np.ones(n), np.eye(len(days))[idx].T, boot]), cfg


def paired(left, right, meta, weights, records, daily):
    """Equivalent to full_control.paired with extra metrics and NA for empty denominators."""
    days, w, cfg = weights
    left_totals = w @ left
    a, b = _stats(left_totals), _stats(w @ right)
    delta = {k: a[k] - b[k] for k in a}
    comparable = (
        abs(delta["inclusion"][0]) <= cfg["inclusion_tolerance"]
        and abs(delta["blocks_if_included"][0]) <= cfg["wait_tolerance"]
    )
    for k, diff in delta.items():
        if meta["kind"] == "matched" and k in ("objective", "penalty"):
            continue
        boot = diff[len(days) + 1 :]
        valid = np.isfinite(boot).sum()
        # No conditioning the interval on nonempty samples.
        lo, hi = np.quantile(boot, (0.025, 0.975)) if valid == len(boot) else (np.nan, np.nan)
        records.append(
            dict(
                **meta,
                metric=k,
                n=round(left_totals[0, -1]),
                clusters=len(left),
                left=a[k][0],
                right=b[k][0],
                delta=diff[0],
                lower=lo,
                upper=hi,
                valid_draws=valid,
                comparable=comparable,
            )
        )
        for j, day in enumerate(days, 1):
            daily.append(
                dict(**meta, metric=k, day=day, n=round(left_totals[j, -1]), delta=diff[j])
            )


def analyze(cfg, freeze_only=False):
    out = Path(cfg["out"])
    path = out / "matching.json"
    rows, regimes, records, daily = [], [], [], []
    validation, blocks = collect(cfg, "validation", "instant", rows, regimes)
    rules = freeze(cfg, blocks)
    if path.exists() and json.loads(path.read_text()) != rules:
        raise ValueError("Frozen weights disagree with validation replay")
    if freeze_only:
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rules, indent=2) + "\n")
            tmp.replace(path)
        return
    saved = json.loads(path.read_text())
    cohort = None
    for scenario in ("instant", "delay_1"):
        cohort, blocks = collect(cfg, "test", scenario, rows, regimes, cohort)
        if cohort.origin.min() - validation.origin.max() <= 25:
            raise ValueError("Context or outcome overlap between validation and test")
        weights = draws(next(iter(blocks.values())).index, cfg)
        table = {k: frame.to_numpy() for k, frame in blocks.items()}
        selected = iter(saved)
        for meta, left, right, members in contrasts(cfg):
            a, b = table[left], table[right]
            if members:
                rule = next(selected)
                if rule["method"] == "outside":
                    continue
                w = rule["weight"]
                mix = (1 - w) * table[rule["left"]] + w * table[rule["right"]]
                if rule["mix_side"] == "left":
                    a = mix
                else:
                    b = mix
            kind = "matched" if members else "direct"
            paired(a, b, dict(**meta, kind=kind, scenario=scenario), weights, records, daily)
    for name, items in (
        ("frontiera", rows),
        ("regimi", regimes),
        ("appaiati", records),
        ("delta_giorni", daily),
    ):
        pd.DataFrame(items).to_csv(out / f"{name}.csv", index=False, na_rep="NA")
    plot(pd.DataFrame(rows), out, cfg)


def plot(rows, out, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    seed, days = cfg["seeds"][0], max(cfg["days"])
    data = rows[(rows.split == "test") & (rows.days == days) & rows.seed.isin((0, seed))].copy()
    data["x"] = 100 * data.inclusion
    data["y"] = data.paid_if_included
    data["arm"] = data.policy.replace(dict.fromkeys(RAMPS, "ramps"))
    marks = {
        "A": ("A · Bellman", "o", "#143757", 12),
        "BK": ("BK · kernel", "+", "#785291", 12),
        "B": ("B · stato", "s", "#137E71", 9),
        "C": ("C · 64 pesi", "D", "#2461BC", 7),
        "D": ("D · fine-tuning", "x", "#C2431B", 6),
        ROLL: ("KAIROS + P50", "v", "#596675", 8),
        "ramps": ("Rampe", "^", "#AB7400", 8),
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex="row", sharey="row")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.79, bottom=0.14, hspace=0.37, wspace=0.10)
    ink = "#143757"
    fig.text(
        0.055,
        0.94,
        "Pagamento per incluso e probabilità di inclusione",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    n = f"{int(data.n.iloc[0]):,}".replace(",", ".")
    fig.text(
        0.055,
        0.90,
        f"Replay di sviluppo del 20–21 luglio 2026 UTC  ·  {n} origini  ·  "
        f"{days} giorni di training  ·  seed {seed}  ·  valutatore history",
        fontsize=12,
        color=ink,
    )
    handles = [
        Line2D(
            [],
            [],
            label=label,
            marker=marker,
            color=c,
            ms=size,
            mew=1.6,
            mfc=c if k in (ROLL, "ramps") else "none",
            ls="",
        )
        for k, (label, marker, c, size) in marks.items()
    ]
    fig.legend(
        handles=handles,
        ncols=len(marks),
        loc="upper left",
        bbox_to_anchor=(0.045, 0.89),
        frameon=False,
        fontsize=11,
        handletextpad=0.18,
        columnspacing=1.4,
    )
    for col, (scenario, title) in enumerate(
        [("instant", "Rialzi immediati"), ("delay_1", "Rialzi con un blocco di ritardo")]
    ):
        sub = data[data.scenario == scenario]
        for j, ax in enumerate(axes[:, col]):
            ax.set_title(
                ("Dettaglio dal 97%" if j else title),
                loc="left",
                fontweight="bold",
                color=ink,
                pad=10,
                fontsize=13,
            )
            points = sub[sub.x >= 97] if j else sub
            for key, (_, marker, c, size) in marks.items():
                group = points[points.arm == key]
                for primary, part in group.groupby(group.level == "M4"):
                    ax.plot(
                        part.x,
                        part.y,
                        marker=marker,
                        color=c,
                        ls="",
                        mfc=c if key in (ROLL, "ramps") else "none",
                        ms=size * (1 if primary else 0.67),
                        mew=1.8 if primary else 1.15,
                        zorder=4 if primary else 3,
                    )
            ax.grid(color="#DEE5EC", lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, colors=ink)
            ax.margins(0.10, 0.14)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.3f}".replace(".", ",")))
            if col == 0:
                ax.set_ylabel("Pagamento per incluso (gwei/gas)", labelpad=9, color=ink)
            if j:
                ax.set_xlabel("Inclusione entro cinque blocchi (%)", color=ink, labelpad=9)
                ax.set_xlim(96.9, 100.1)
    fig.text(
        0.055,
        0.044,
        "Per ciascuna politica il simbolo grande indica M4. I piccoli mostrano le altre penalità "
        "provate. I punti coincidenti sono sovrapposti.",
        fontsize=11,
        color=ink,
    )
    fig.savefig(out / "frontiera.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    analyze(
        json.loads(Path(__file__).with_name("config.json").read_text()), parser.parse_args().freeze
    )
