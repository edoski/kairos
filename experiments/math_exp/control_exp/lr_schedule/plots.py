"""Plot LR, guide score and paired economic contrasts."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .prepare import EPOCHS, OUT, SEEDS

INK, GRAY, FIXED, ADAPTIVE = "#172E44", "#486277", "#BD531F", "#007570"
mpl.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": GRAY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#DCE5EC",
        "axes.grid.axis": "y",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "figure.dpi": 150,
        "font.family": "DejaVu Sans",
    }
)


def number(n, places=0):
    return f"{n:,.{places}f}".translate(str.maketrans(",.-", ".,−"))


def figure(title, subtitle, note, nrows, height):
    fig, grid = plt.subplots(nrows, 2, figsize=(11.8, height))
    fig.subplots_adjust(
        left=0.116,
        right=0.973,
        bottom=1.03 / height,
        top=1 - 1.6 / height,
        wspace=0.29,
        hspace=0.61,
    )
    fig.text(
        0.035,
        1 - 0.28 / height,
        "KAIROS    /    TCN CON ATTIVITÀ      •      ADAMW",
        fontsize=9,
        color=ADAPTIVE,
        weight="bold",
    )
    fig.text(0.034, 1 - 0.63 / height, title, fontsize=18, weight="bold")
    fig.text(0.035, 1 - 0.94 / height, subtitle, color=GRAY, fontsize=10.4)
    fig.text(0.036, 0.16 / height, note, fontsize=9.4, color=GRAY, linespacing=1.5)
    return fig, grid


def guide_plot(curves):
    fig, grid = figure(
        "Quando si riduce il learning rate",
        "La linea turchese segue il piano adattivo. L’arancione identifica il piano fisso.",
        "I cerchi arancioni mostrano i quattro CRPS disponibili per il fisso.\n"
        "CRPS su 50.038 origini prima del kernel. Valori più bassi sono migliori.",
        2,
        7.3,
    )
    for col, seed in enumerate(SEEDS):
        lr, score = grid[:, col]
        data = curves[curves.seed == seed]
        a = data[data.arm == "adaptive"]
        f = data[data.arm == "fixed"]
        cuts = a[a.reduced]
        lr.set_title(f"Seme {seed}   ·   learning rate effettivo", loc="left", pad=12, fontsize=11)
        lr.set_yscale("log")
        lr.set_ylim(7e-6, 1.6e-3)
        lr.set_yticks([1e-5, 1e-4, 1e-3], ["0,00001", "0,0001", "0,001"])
        lr.minorticks_off()
        lr.step(f.epoch, f.lr, color=FIXED, linestyle="--", lw=2, where="post")
        lr.step(a.epoch, a.lr, color=ADAPTIVE, lw=2.1, where="post")
        lr.scatter(cuts.epoch + 1, cuts.next_lr, color=ADAPTIVE, s=24, zorder=3)
        score.set_title(f"Seme {seed}   ·   CRPS sulla guida", loc="left", pad=12, fontsize=11)
        score.plot(a.epoch, a.guide_crps, color=ADAPTIVE, lw=1.55)
        selected = a[a.epoch.isin(EPOCHS)]
        score.scatter(selected.epoch, selected.guide_crps, color=ADAPTIVE, s=36, zorder=3)
        score.scatter(
            f.epoch, f.guide_crps, facecolors="none", edgecolor=FIXED, s=75, linewidth=1.8, zorder=4
        )
        score.yaxis.set_major_formatter(FuncFormatter(lambda x, _: number(x, 5)))
        score.yaxis.set_major_locator(MaxNLocator(5))
        score.set_xlabel("Epoca", labelpad=5)
        for ax in (lr, score):
            ax.set_xticks([18, 30, 40, 50, 60, 70, 80, 90, 100])
            ax.set_xlim(16, 102)
    fig.savefig(OUT / "learning_rate_crps.png", dpi=180)
    plt.close(fig)


def differences(contrasts):
    fig, grid = figure(
        "Dalla previsione al costo di Bellman",
        "Adattivo meno fisso alla stessa epoca. Sotto lo zero è favorito l’adattivo.",
        "Le barre mostrano gli IC al 95% da blocchi appaiati di tre giorni.\n"
        "Il replay è retrospettivo. Il kernel è ristimato sul training a ogni checkpoint.",
        3,
        9.0,
    )
    labels = [
        ("encoder_crps", "CRPS encoder", 1e6),
        ("kernel_crps", "CRPS kernel", 1e6),
        ("cost_wei", "Costo", 1e-3),
    ]
    styles = [
        ("selection", FIXED, "o", "Selezione  ·  14 giorni"),
        ("replay", ADAPTIVE, "s", "Replay  ·  45 giorni"),
    ]
    fig.legend(
        handles=[Line2D([], [], marker=m, color=c, label=s, markersize=7) for _, c, m, s in styles],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.988),
        ncol=2,
        frameon=False,
    )
    for row, (metric, label, scale) in enumerate(labels):
        limits = []
        for col, seed in enumerate(SEEDS):
            ax = grid[row, col]
            ax.set_title(f"Seme {seed}   ·   {label}", loc="left", pad=10, fontsize=11)
            ax.axhline(0, color=INK, lw=0.95)
            for i, (split, color, marker, _) in enumerate(styles):
                d = contrasts[
                    (contrasts.seed == seed)
                    & (contrasts.split == split)
                    & (contrasts.test == "same_epoch")
                ]
                assert len(d) == 4
                x = np.array(EPOCHS) + (-1.3 if i == 0 else 1.3)
                y, lo, hi = [
                    d[f"{metric}_{stat}"].to_numpy() * scale for stat in ("delta", "lo", "hi")
                ]
                limits += [lo.min(), hi.max()]
                ax.errorbar(
                    x,
                    y,
                    yerr=[y - lo, hi - y],
                    color=color,
                    marker=marker,
                    lw=1.45,
                    ms=5.5,
                    capsize=3.5,
                    elinewidth=1.3,
                )
            ax.set_xlim(11, 107)
            ax.set_xticks(EPOCHS)
            ax.set_ylabel("Migliaia di wei/gas" if row == 2 else "Δ CRPS × 10⁶")
            if row == 2:
                ax.set_xlabel("Epoca")
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: number(x)))
        pad = (max(limits) - min(limits)) * 0.1
        for ax in grid[row]:
            ax.set_ylim(min(limits) - pad, max(limits) + pad)
    fig.savefig(OUT / "costo_bellman.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    guide_plot(pd.read_csv(OUT / "curves.csv"))
    differences(pd.read_csv(OUT / "contrasts.csv"))
