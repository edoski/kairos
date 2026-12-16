"""Plot evaluated policies only. The right panel enlarges the high-inclusion region."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

INK = "#172D40"
TEAL = "#006D79"
RED = "#BD4A23"
PURPLE = "#7448A6"
SLATE = "#485F72"
BLUE = "#2357B2"


def plot(dest):
    frame = pd.read_csv(dest / "frontiera.csv")
    data = frame[frame.scenario == "instant"].set_index("policy")
    bellman = data[data.M_gwei.notna()]
    near = json.loads((dest / "selection.json").read_text())["near"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.35), width_ratios=(1, 1.12))
    fig.subplots_adjust(left=0.077, right=0.976, top=0.755, bottom=0.18, wspace=0.225)
    fig.text(
        0.026,
        0.929,
        "Costo per incluso e probabilità di inclusione entro cinque blocchi",
        size=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.026,
        0.877,
        "20–21 luglio 2026 UTC  /  13.141 origini  /  Valutatore history  /  Rialzi istantanei",
        size=11.6,
        color=SLATE,
    )
    marks = [
        ("Bellman", "o", TEAL),
        ("KAIROS + P50", "s", BLUE),
        ("Rampe", "^", RED),
        ("Miscela del 19 luglio", "D", PURPLE),
    ]
    fig.legend(
        [Line2D([], [], marker=m, color=c, ls="", markersize=8) for _, m, c in marks],
        [t for t, _, _ in marks],
        loc="upper right",
        bbox_to_anchor=(0.985, 0.855),
        frameon=False,
        ncol=4,
        fontsize=11,
        labelcolor=INK,
        handletextpad=0.2,
        columnspacing=1.5,
    )
    for i, ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE5EC", lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#A3B4BE")
        ax.tick_params(length=0, pad=6, labelsize=10.4, colors=SLATE)
        ax.set_xlabel("Inclusione entro 5 blocchi (%)", color=SLATE, size=11.4, labelpad=9)
        ax.set_title(
            ["Tutte le policy", "Dettaglio oltre il 97,5%"][i],
            loc="left",
            color=INK,
            weight="bold",
            size=12,
            pad=9,
        )
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.3f}".replace(".", ",")))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
        ax.scatter(
            bellman.inclusion_pct,
            bellman.cost_incl,
            color=TEAL,
            s=26,
            zorder=3,
            edgecolors="white",
            linewidths=0.35,
        )
        for key, mark, col in [
            ("rolling_p50", "s", BLUE),
            ("ramp_mix", "D", PURPLE),
            *((f"rise_{x}_{10 * x}m", "^", RED) for x in (3, 10, 30)),
        ]:
            r = data.loc[key]
            ax.scatter(
                r.inclusion_pct,
                r.cost_incl,
                marker=mark,
                color=col,
                s=82,
                linewidths=0.9,
                edgecolors="white",
                zorder=4,
            )
    a, b = axes
    a.set(
        xlim=(13, 104),
        ylim=(0.026, 0.242),
        xticks=[20, 40, 60, 80, 100],
        yticks=[0.04, 0.08, 0.12, 0.16, 0.20, 0.24],
    )
    a.set_ylabel("Pagamento per incluso (gwei/gas)", color=SLATE, size=11.4, labelpad=9)
    b.set(
        xlim=(97.5, 99.68),
        ylim=(0.121, 0.1685),
        xticks=[97.5, 98, 98.5, 99, 99.5],
        yticks=[0.125, 0.135, 0.145, 0.155, 0.165],
    )

    def label(ax, key, txt, position, color=TEAL, align="left"):
        r = data.loc[key]
        ax.annotate(
            txt,
            xy=(r.inclusion_pct, r.cost_incl),
            xytext=position,
            color=color,
            ha=align,
            va="center",
            fontsize=10.3,
            weight="bold",
            zorder=5,
            arrowprops=dict(arrowstyle="-", lw=0.85, color=color, shrinkB=5, shrinkA=3),
        )

    a.vlines(
        data.loc[near, "inclusion_pct"],
        data.loc[near, "cost_incl"],
        data.loc["rolling_p50", "cost_incl"],
        lw=1.1,
        color="#92ACB8",
        ls=(0, (3, 3)),
    )
    label(a, "rolling_p50", "KAIROS + P50   0,224665", (28, 0.214), BLUE)
    label(a, near, "M ≈ 0,242905   0,109304", (47, 0.138))
    label(a, "M=0.05", "M = 0,05", (17, 0.070))
    label(a, "M=0.125", "M = 0,125", (42, 0.048))
    label(b, "rise_30_300m", "30 → 300", (99.14, 0.163), RED, "right")
    label(b, "ramp_mix", "Miscela", (98.66, 0.156), PURPLE, "right")
    label(b, "rise_10_100m", "10 → 100", (97.63, 0.142), RED)
    label(b, "rise_3_30m", "3 → 30", (98.10, 0.1229), RED)
    label(b, "M=0.75", "M = 0,75", (97.53, 0.129))
    label(b, "M=2", "M = 2", (98.23, 0.1262))
    label(b, "M=2.2421875", "M ≈ 2,242", (99.03, 0.129))
    label(b, "M4", "M3 / M4", (98.51, 0.1448), "#006D79", "right")
    label(b, "M5", "M5", (99.33, 0.143))
    fig.text(
        0.026,
        0.028,
        "Ogni punto rappresenta una policy simulata. M è in gwei/gas. "
        "Le rampe indicano la tip iniziale e finale in milioni di wei/gas.",
        size=10.5,
        color=SLATE,
    )
    fig.savefig(dest / "frontiera.png", dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
