"""Rebuild the three report figures from the public result tables."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from .replay import OUT

INK, GRAY, A, B, GRID = "#132f46", "#476273", "#206294", "#ae480b", "#d8e3e7"


def number(x, d=1):
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def page(title, subtitle):
    fig = plt.figure(figsize=(11, 5.75), facecolor="white")
    fig.text(0.055, 0.91, title, fontsize=18, weight="bold", color=INK)
    fig.text(0.055, 0.846, subtitle, fontsize=11, color=GRAY)
    return fig


def save(fig, file, note):
    fig.text(0.055, 0.044, note, fontsize=10, color=GRAY)
    fig.savefig(OUT / file, dpi=160)
    plt.close(fig)


def coverage():
    rates = pd.read_csv(OUT / "rates.csv").query('day=="all" and window=="fresh"')
    fig = page(
        "Solo tre parent con un’offerta vicina a B",
        "Prime offerte nel secondo prima del cutoff, cap ampio. Totale di 11.928 origini.",
    )
    ax = fig.add_axes([0.16, 0.19, 0.76, 0.55])
    ax.axhspan(1.55, 2.45, color="#eef5f5")
    for arm, dy, color in [("A", -0.16, A), ("B", 0.16, B)]:
        sub = rates[rates.arm == arm].sort_values("width")
        y = np.arange(4) + dy
        ax.barh(y, sub.parents, height=0.24, color=color)
        for yi, n in zip(y, sub.parents, strict=True):
            ax.text(n + 1, yi, str(n), va="center", color=color, weight="bold")
    ax.set_yticks(range(4), ["Esatta", "±10%", "±20%", "±30%"])
    ax.get_yticklabels()[2].set_weight("bold")
    ax.set_xlim(0, 86)
    ax.invert_yaxis()
    ax.set_xlabel("Parent distinti con almeno una transazione nella banda")
    ax.grid(axis="x", color=GRID)
    fig.text(0.165, 0.775, "A    10.000.000 wei/gas", color=A, weight="bold")
    fig.text(0.52, 0.775, "B    3.191.935 wei/gas", color=B, weight="bold")
    save(
        fig,
        "copertura.png",
        "Banda primaria (±20%). Nessun parent in comune fra le 73 origini di A e le 3 di B.",
    )


def intervals():
    data = pd.read_csv(OUT / "contrasts.csv").query('width==20 and window=="uncut"')
    fig = page(
        "La stima cambia con la popolazione osservata",
        "Primo blocco, B meno A. Il test primario non ha coppie in nessuna delle due giornate.",
    )
    fig.text(
        0.055,
        0.745,
        "Sensibilità a 12 s   •   Cap sufficiente per la tip iniziale   •   Banda ±20%",
        color=INK,
        weight="bold",
    )
    ax = fig.add_axes([0.20, 0.26, 0.45, 0.43])
    margin = pd.read_csv(OUT / "thresholds.csv").threshold_pp
    ax.axvspan(-margin.max(), -margin.min(), color="#f7dbbc")
    ax.axvline(0, color=INK, lw=1)
    ax.grid(axis="x", color=GRID)
    ax.set_xlim(-36, 12)
    ax.set_ylim(-0.6, 2.6)
    ax.set_yticks([2, 1, 0], ["20 luglio", "21 luglio", "Insieme"])
    ax.get_yticklabels()[2].set_weight("bold")
    ax.set_xlabel("Δ inclusione, punti percentuali")
    for y, r in zip([2, 1, 0], data.itertuples(), strict=True):
        color = INK if y == 0 else A
        ax.plot([r.boot_lo_pp, r.boot_hi_pp], [y, y], lw=3, color=color, marker="|", ms=11)
        ax.scatter(r.adjusted_pp, y, s=80, c=color, zorder=3)
        ax.text(
            14,
            y,
            f"{number(r.adjusted_pp)}  [{number(r.boot_lo_pp)}, {number(r.boot_hi_pp)}]",
            color=color,
            va="center",
            weight="bold",
        )
        ax.text(40, y, str(r.pairs), ha="center", va="center", color=color)
    ax.text(14, 2.54, "Δ  [IC 95%]", color=GRAY, fontsize=10)
    ax.text(40, 2.54, "Coppie", ha="center", color=GRAY, fontsize=10)
    fig.text(
        0.055,
        0.125,
        "In arancio le soglie di validazione. Bootstrap su intervalli UTC di tre ore.",
        color=GRAY,
        fontsize=10,
    )
    save(
        fig,
        "inclusione.png",
        "Solo 47 parent di B su 11.928. L’intervallo prudente aggregato va da −100 a +79,53 punti.",
    )


def impact():
    df = pd.read_csv(OUT / "curve.csv").query("loss_pp<=6")
    fig = page(
        "Il risparmio può restare quando H5 è già fuori soglia",
        "B meno A sulle 11.928 origini. Varia solo la probabilità iniziale di B.",
    )
    for i, (key, title) in enumerate(
        [
            ("delta_h5_pp", "Inclusione entro 5 blocchi · punti %"),
            ("delta_fee", "Fee per incluso · gwei/gas"),
        ]
    ):
        ax = fig.add_axes([0.115 + 0.486 * i, 0.245, 0.35, 0.438])
        if i == 0:
            ax.axhspan(-0.1, 0.1, color="#e1f4ef")
            ax.axhline(-0.1, ls="--", color=GRAY, lw=1)
            ax.set_ylim(-0.51, 0.10)
        for sc, color in [("instant", A), ("delay_1", B)]:
            v = df[df.scenario == sc]
            ax.plot(v.loss_pp, v[key], color=color, lw=2.8)
            u = v[v.loss_pp.isin([1, 3, 5])]
            ax.scatter(u.loss_pp, u[key], color=color, s=32, zorder=4)
        ax.set_xlim(0, 6)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _, d=1 if i == 0 else 4: number(x, d)))
        ax.set_xlabel("Perdita iniziale ipotizzata (punti %)")
        ax.set_title(title, fontsize=11, color=INK, loc="left", pad=10, weight="bold")
        ax.grid(axis="y", color=GRID)
    fig.text(0.115, 0.767, "Rialzo immediato", color=A, weight="bold")
    fig.text(0.39, 0.767, "Rialzo con un blocco di ritardo", color=B, weight="bold")
    save(
        fig,
        "impatto.png",
        "In verde la parità H5. Scenari uniformi ipotetici, con eseguibilità dei rialzi ignota.",
    )


def plot():
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GRID,
            "axes.labelcolor": GRAY,
            "axes.axisbelow": True,
            "xtick.color": GRAY,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "font.size": 11,
            "axes.labelpad": 9,
            "xtick.major.pad": 6,
            "ytick.major.pad": 8,
        }
    )
    coverage()
    intervals()
    impact()
