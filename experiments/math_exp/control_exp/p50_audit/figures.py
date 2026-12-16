"""Rebuild print and screen figures solely from the aggregate audit tables."""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

INK = "#143148"
SLATE = "#455F71"
TEAL = "#006F70"
ORANGE = "#BD491A"
BLUE = "#2553A2"
PURPLE = "#733E89"
GREY = "#DAE3EA"
QUOTAS = np.arange(0, 151, 25)
ROLL = [f"K{x}" for x in QUOTAS]
CUM = [f"cum{i}_pct" for i in range(1, 6)]
mpl.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "axes.labelcolor": INK,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GREY,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 1.3,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "svg.hashsalt": "kairos-p50",
    }
)


def it(v, prec=2):
    return f"{v:,.{prec}f}".translate(str.maketrans(",.-", ".,−"))


def figure(mm, title, caption):
    fig = plt.figure(figsize=(175 / 25.4, mm / 25.4), dpi=144)
    fig.text(0.01, 1 - 1 / mm, title, va="top", fontsize=11, weight="bold")
    fig.text(0.01, 1 - 6.8 / mm, caption, va="top", color=SLATE)
    return fig


def grid(ax, prec=2):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: it(y, prec)))
    ax.grid(axis="y", color=GREY, linewidth=0.6)


def save(fig, out, stem):
    fig.canvas.draw()
    # Check visible artists, including labels, at the final print aspect ratio.
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    assert min(box.x0, box.y0, w - box.x1, h - box.y1) >= 0, (stem, box)
    for ext, meta in (("png", {}), ("svg", {"Date": None}), ("pdf", {"CreationDate": None})):
        fig.savefig(out / f"{stem}.{ext}", dpi=300, metadata=meta)
    plt.close(fig)


def accounting(data, out):
    r = data.loc["totale"]
    cohort = f"Massa comune attesa di {it(r.massa)} inclusioni su {it(r.n, 0)} origini"
    fig = figure(
        88, "Base fee e tip pagate sulle inclusioni comuni", cohort + "  ·  Rialzi immediati"
    )
    ax = fig.add_axes((0.225, 0.19, 0.75, 0.52))
    bars = [
        (2, r.k_base, r.k_tip, "KAIROS + P50"),
        (1, r.b_base, r.b_tip, "Bellman M4"),
        (0, r.k_base, 0, "KAIROS solo base\nesiti invariati"),
    ]
    for y, base, tip, _ in bars:
        style = dict(color=TEAL) if y else dict(color="white", edgecolor=TEAL, hatch="////")
        b = ax.barh(y, base, 0.57, **style, label="Base fee" if y == 2 else None)
        t = ax.barh(y, tip, 0.57, left=base, color=ORANGE, label="Tip" if y == 2 else None)
        np.testing.assert_allclose([b[0].get_width(), t[0].get_width()], [base, tip])
        if y:
            ax.text(
                base / 2, y, it(base, 6), color="white", va="center", ha="center", weight="bold"
            )
            if y == 2:
                ax.text(
                    base + tip / 2,
                    y,
                    it(tip, 6),
                    color="white",
                    va="center",
                    ha="center",
                    weight="bold",
                )
            else:
                ax.annotate(
                    "Tip " + it(tip, 6),
                    (base + tip / 2, y - 0.15),
                    xytext=(0.16, y - 0.48),
                    color=ORANGE,
                    va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.8, color=ORANGE),
                )
        ax.text(base + tip + 0.006, y, it(base + tip, 6), va="center", weight="bold")
    ax.set(
        yticks=[y for y, *_ in bars],
        yticklabels=[s for *_, s in bars],
        xlim=(0, 0.268),
        xlabel="Pagamento per incluso comune (gwei/gas)",
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: it(x)))
    ax.grid(axis="x", color=GREY, lw=0.65)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2)
    fig.text(0.51, 0.75, "Tratteggio = scorporo contabile sul replay P50", color=SLATE)
    save(fig, out, "scorporo")


def differences(data, out):
    r = data.loc["totale"]
    fig = figure(
        96,
        "Scarti appaiati per giorno e fascia di prezzo all’origine",
        f"Bellman M4 meno KAIROS + P50  ·  {it(r.massa)} inclusioni comuni attese"
        f" su {it(r.n, 0)} origini  ·  gwei/gas",
    )
    d = data.loc[["20/07", "21/07", "F1", "F2", "F3", "F4"]]
    y = [5.5, 4.5, 3, 2, 1, 0]
    for i, (metric, title, color) in enumerate(
        [("delta_base", "Differenza di base fee", TEAL), ("delta_tip", "Differenza di tip", ORANGE)]
    ):
        ax = fig.add_axes((0.225 + i * 0.405, 0.15, 0.347, 0.60))
        bars = ax.barh(y, d[metric], 0.55, color=color)
        np.testing.assert_allclose([b.get_width() for b in bars], d[metric])
        extent = abs(d[metric]).max()
        ax.set_xlim((-0.06 * extent, 1.65 * extent) if i == 0 else (-1.65 * extent, 0.06 * extent))
        ax.axvline(0, color=INK, lw=0.65)
        ax.axhline(3.75, color=GREY, lw=0.8)
        ax.set_title(title, fontsize=9, weight="bold", loc="left", color=color, pad=6)
        ax.set_yticks(
            y,
            [f"{k}     {it(m)}" for k, m in zip(d.index, d.massa, strict=True)]
            if not i
            else [""] * len(d),
        )
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _, p=3 - i: it(x, p)))
        for pos, v in zip(y, d[metric], strict=True):
            ax.text(
                v + np.sign(v) * 0.05 * extent,
                pos,
                ("+" if v > 0 else "") + it(v, 6),
                ha="left" if v > 0 else "right",
                va="center",
                weight="bold",
                color=color,
            )
    fig.text(0.032, 0.785, "Gruppo    Massa", color=SLATE, weight="bold")
    fig.text(
        0.01,
        0.02,
        "Scale distinte. Le due giornate e le quattro fasce suddividono"
        " la stessa massa comune attesa.",
        color=SLATE,
    )
    save(fig, out, "delta")


def quota(d, out):
    ks = d.loc[ROLL]
    fig = figure(
        136,
        "Servizio e spesa al variare della quota di P50",
        f"{it(d.n.iloc[0], 0)} origini  ·  Rolling invariato  ·  Zona grigia oltre il 100%"
        " per la sensibilità  ·  Rialzi M4 immediati",
    )
    for i, (key, title) in enumerate(
        [
            ("inclusion_pct", "Inclusione entro H5 (%)"),
            ("spend_origin", "Spesa per origine (gwei/gas)"),
        ]
    ):
        ax = fig.add_axes((0.085 + i * 0.495, 0.598, 0.392, 0.233))
        ax.set_title(title, fontsize=9, loc="left", weight="bold", pad=6)
        ax.axvspan(100, 161, color="#EEF2F5")
        series = ax.scatter(QUOTAS, ks[key], color=BLUE, s=22, zorder=3)
        np.testing.assert_allclose(series.get_offsets()[:, 1], ks[key])
        ax.scatter([0], [ks.at["K0", key]], marker="X", color=ORANGE, s=46, zorder=4)
        ax.scatter([100], [ks.at["K100", key]], marker="s", color=BLUE, s=45, zorder=4)
        ax.set(xlim=(-10, 160), xticks=QUOTAS, xlabel="Quota di P50 (%)")
        grid(ax, 2 if i else 0)
    ax = fig.add_axes((0.085, 0.115, 0.392, 0.295))
    ax.set_title("Cumulata su tutte le origini (%)", fontsize=9, loc="left", weight="bold", pad=6)
    for key, col, mark, name, ls in [
        ("M4", TEAL, "o", "Bellman M4", "-"),
        ("K100", BLUE, "s", "P50", "-"),
        ("K0", ORANGE, "X", "Tip zero", "-."),
    ]:
        (line,) = ax.plot(
            range(1, 6),
            d.loc[key, CUM].astype(float),
            marker=mark,
            markersize=4.5,
            lw=1.5,
            color=col,
            label=name,
            ls=ls,
        )
        np.testing.assert_allclose(line.get_ydata()[-1], d.loc[key, "inclusion_pct"])
    grid(ax, 0)
    ax.set(
        ylim=(0, 105),
        xticks=range(1, 6),
        yticks=range(0, 101, 25),
        xlabel="Blocco dal cutoff iniziale",
    )
    fig.legend(loc="center", bbox_to_anchor=(0.28, 0.489), ncol=3)
    # A numerical companion makes the near-coincident cumulative curves readable.
    for i, key in enumerate([None, *ROLL, "M4"]):
        highlighted = key in ("K0", "K100", "M4", None)
        color = {"K0": ORANGE, "K100": BLUE, "M4": TEAL}.get(key, INK)
        values = (
            ["Quota", "H1", "H2", "H3", "H4", "H5"]
            if not key
            else [
                key[1:] + "%" if key.startswith("K") else key,
                *(it(v, 1) for v in d.loc[key, CUM]),
            ]
        )
        for j, v in enumerate(values):
            fig.text(
                0.584 + j * 0.076,
                0.453 - 0.041 * i,
                v,
                color=color,
                ha="right",
                weight="bold" if highlighted else "normal",
            )
    fig.text(0.538, 0.493, "Cumulata per blocco (%)", weight="bold", fontsize=9)
    save(fig, out, "quota")


def frontier(d, out):
    fig = figure(
        136,
        "Costo per incluso e probabilità di inclusione entro H5",
        f"{it(d.n.iloc[0], 0)} origini  ·  Ogni punto è un replay"
        "  ·  L’anello evidenzia M4 e il riferimento a servizio comparabile",
    )
    labels = [
        ("Bellman per M", TEAL, "o"),
        ("Quota P50", BLUE, "s"),
        ("Tip zero", ORANGE, "X"),
        ("Rampe", SLATE, "^"),
        ("Miscela", PURPLE, "D"),
    ]
    handles = [
        Line2D([], [], marker=m, color=c, ls="", markersize=5, label=s) for s, c, m in labels
    ]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.50, 0.875), ncol=5)
    fig.text(0.01, 0.503, "Pagamento per incluso (gwei/gas)", rotation=90, va="center")
    fig.text(0.54, 0.073, "Inclusione entro cinque blocchi (%)", ha="center")
    for j, (scenario, title, other) in enumerate(
        [
            ("instant", "Rialzi immediati", "ramp_mix"),
            ("delay_1", "Rialzi ritardati di un blocco", "rise_10_100m"),
        ]
    ):
        s = d[d.scenario == scenario].set_index("policy")
        m4, comp = s.loc["M4"], s.loc[other]
        assert abs(m4.inclusion_pct - comp.inclusion_pct) <= 0.1
        assert abs(m4.wait_blocks - comp.wait_blocks) <= 0.25
        for z in range(2):
            ax = fig.add_axes((0.111 + 0.477 * z, 0.55 - j * 0.39, 0.39, 0.23))
            ax.set_title(
                title if not z else "Dettaglio oltre il 97,5%",
                fontsize=8.5,
                loc="left",
                weight="bold",
                pad=5,
            )
            if z:
                ax.set(
                    xlim=(97.5, 99.7),
                    ylim=(0.120, 0.169),
                    xticks=[97.5, 98, 98.5, 99, 99.5],
                    yticks=[0.12, 0.13, 0.14, 0.15, 0.16],
                )
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: it(x, 1)))
            else:
                ax.set(
                    xlim=(10, 104),
                    ylim=(0.024, 0.303),
                    xticks=[20, 40, 60, 80, 100],
                    yticks=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
                )
            grid(ax)
            groups = [
                s[s.index.str.startswith("M")],
                s.loc[ROLL[1:]],
                s.loc[["K0"]],
                s[s.index.str.startswith("rise_")],
                s.loc[["ramp_mix"]],
            ]
            assert sum(map(len, groups)) == len(s)
            for g, (_, color, marker) in zip(groups, labels, strict=True):
                pts = g[["inclusion_pct", "cost_incl"]]
                if not z:
                    assert pts.inclusion_pct.between(*ax.get_xlim()).all()
                    assert pts.cost_incl.between(*ax.get_ylim()).all()
                art = ax.scatter(
                    *pts.values.T,
                    color=color,
                    marker=marker,
                    s=12 if color == TEAL else 28,
                    edgecolors="white",
                    linewidths=0.35,
                    zorder=3,
                )
                np.testing.assert_allclose(art.get_offsets(), pts)
            if z:
                points = s.loc[["M4", other], ["inclusion_pct", "cost_incl"]]
                ax.scatter(
                    *points.values.T,
                    s=80,
                    facecolors="none",
                    edgecolors=INK,
                    linewidth=1.0,
                    zorder=4,
                )
                plan = [
                    ("M4", "M4", (99.25, 0.144) if not j else (97.73, 0.146), TEAL),
                    ("ramp_mix", "Miscela", (97.66, 0.16) if not j else (97.72, 0.161), PURPLE),
                    ("rise_10_100m", "10→100", (97.64, 0.145) if not j else (98.87, 0.138), SLATE),
                ]
            else:
                plan = [
                    (key, it(pct, 0) + "%", (46, 0.146 + i * 0.026), BLUE)
                    for i, (key, pct) in enumerate(zip(ROLL[1:], QUOTAS[1:], strict=True))
                ]
                plan.extend(
                    [
                        ("K0", "Tip zero", (17, 0.115), ORANGE),
                        ("M=0.05", "M 0,05", (14, 0.077), TEAL),
                        ("M=0.242904663", "M ≈ 0,243", (68, 0.057), TEAL),
                    ]
                )
            for key, label, xy, color in plan:
                row = s.loc[key]
                ax.annotate(
                    label,
                    (row.inclusion_pct, row.cost_incl),
                    xytext=xy,
                    fontsize=7.6,
                    color=color,
                    va="center",
                    weight="bold" if key in ("K0", "K100", "M4") else "normal",
                    arrowprops=dict(arrowstyle="-", lw=0.6, color=color, shrinkB=4, shrinkA=1),
                )
        fig.text(
            0.112,
            0.472 if j == 0 else 0.014,
            "Fuori supporto sul totale dei tentativi   ·   "
            f"Tip zero {it(s.at['K0', 'out_pct'], 1)}%"
            f"   ·   P50 {it(s.at['K100', 'out_pct'], 1)}%   ·   M4 {it(m4.out_pct, 1)}%"
            f"   ·   {'10→100' if j else 'miscela'} {it(comp.out_pct, 1)}%",
            color=SLATE,
        )
    save(fig, out, "frontiera")


def main(out):
    data = pd.read_csv(out / "risultati.csv")
    d = data[data.scenario.isin(["instant", "delay_1"]) & data.gruppo.eq("totale")]
    common = pd.read_csv(out / "scorporo.csv").set_index("gruppo")
    assert not d.duplicated(["scenario", "policy"]).any()
    assert d.n.eq(common.loc["totale", "n"]).all()
    np.testing.assert_allclose(d.cost_incl, d.base_incl + d.tip_incl)
    np.testing.assert_allclose(d.inclusion_pct, 100 * d.included_mass / d.n)
    np.testing.assert_allclose(d.spend_origin, d.included_mass * d.cost_incl / d.n)
    np.testing.assert_allclose(d.cum5_pct, d.inclusion_pct)
    np.testing.assert_allclose(
        d[CUM],
        np.cumsum(d[[f"h{i}_pct" for i in range(1, 6)]].to_numpy(), axis=1)
        * d.inclusion_pct.to_numpy()[:, None]
        / 100,
    )
    np.testing.assert_allclose(d.out_pct, d.out_mass * 100 / d.attempts)
    assert (np.diff(d[CUM], axis=1) >= -1e-10).all()
    np.testing.assert_allclose(common.b_tip - common.k_tip, common.delta_tip)
    np.testing.assert_allclose(common.b_base - common.k_base, common.delta_base)
    np.testing.assert_allclose(common.delta_base + common.delta_tip, common.delta_totale)
    for groups in [["20/07", "21/07"], ["F1", "F2", "F3", "F4"]]:
        g = common.loc[groups]
        np.testing.assert_allclose(g.massa.sum(), common.loc["totale", "massa"])
        for v in ("delta_base", "delta_tip"):
            np.testing.assert_allclose(np.average(g[v], weights=g.massa), common.at["totale", v])
    accounting(common, out)
    differences(common, out)
    quota(d[d.scenario == "instant"].set_index("policy"), out)
    frontier(d, out)
    print("PASS 4 figures × 3 formats, data and label bounds")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
