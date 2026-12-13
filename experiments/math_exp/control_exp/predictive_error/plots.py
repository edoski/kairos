"""Three historical diagnostics from the verified fold tables."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

from .audit import DEST

INK = "#142C46"
COLORS = {
    "base": INK,
    "tcn": "#BA530B",
    "activity": "#007964",
    "first": "#64748B",
    "persistence": "#657788",
}
LABELS = {
    "base": "MLP 64×4",
    "first": "MLP 32×4",
    "tcn": "TCN",
    "activity": "TCN + attività",
    "persistence": "Persistenza",
}
ARMS = ("base", "tcn", "activity")
plt.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9AABBB",
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
    }
)


def historical(name):
    return pd.read_csv(DEST / f"{name}.csv").query('fold == "testing"')


def finish(fig, name, note):
    fig.text(0.017, 0.028, note, fontsize=9.6, color="#405871")
    fig.savefig(DEST / (name + ".png"), dpi=165, bbox_inches="tight", pad_inches=0.17)
    plt.close(fig)


def errors():
    tab = historical("forecast")
    paired = historical("paired_forecast").query('metric=="mse" and ref=="base" and h>0')
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.35))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.22, top=0.76, wspace=0.27)
    fig.text(0.017, 0.935, "Fullness futura   /   errore per orizzonte", size=17, weight="bold")
    for arm in ("persistence", *ARMS):
        t = tab[tab.arm == arm]
        ax.plot(t.h, t.rmse, "o-", markersize=5, lw=2, label=LABELS[arm], color=COLORS[arm])
    ax.set_title("RMSE sulla scala 0–2", loc="left", pad=10, fontsize=12)
    ax.legend(ncol=2, frameon=False, fontsize=9, loc="center")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    bx.axhline(0, color=INK, lw=1)
    for arm, dx in (("tcn", -0.09), ("activity", 0.09)):
        t = paired[paired.arm == arm]
        bx.errorbar(
            t.h + dx,
            t.delta * 1e4,
            yerr=np.array([t.delta - t.lo, t.hi - t.delta]) * 1e4,
            color=COLORS[arm],
            fmt="o",
            capsize=4,
            lw=2,
            ms=6,
        )
    bx.set_title("Δ MSE rispetto a MLP 64×4, in unità di 10⁻⁴", loc="left", pad=10, fontsize=12)
    for panel in (ax, bx):
        panel.grid(axis="y", color="#E0E7ED")
        panel.set_axisbelow(True)
        panel.set_xticks(range(1, 5), [f"h+{i}" for i in range(1, 5)])
        panel.set_xlim(0.55, 4.45)
    finish(
        fig,
        "errore",
        "321.066 origini storiche   •   A destra, valori negativi indicano meno errore. "
        "Barre al 95% con blocchi di tre giorni UTC.",
    )


def calibration():
    tab = historical("calibration")
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.2), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.24, top=0.73, wspace=0.17)
    fig.text(
        0.017,
        0.93,
        "Calibrazione   /   probabilità che la fullness sia al più 1",
        size=17,
        weight="bold",
    )
    for h, ax in enumerate(axes, 1):
        ax.plot([0, 1], [0, 1], "--", color="#99A8B6", lw=1.2)
        for arm, shape in zip(ARMS, ("o", "s", "^"), strict=True):
            t = tab[(tab.arm == arm) & (tab.h == h) & (tab.n >= 100)]
            ax.plot(
                t.predicted,
                t.observed,
                marker=shape,
                markersize=4,
                lw=1.2,
                color=COLORS[arm],
                label=LABELS[arm],
            )
        ax.set_title(f"h+{h}", fontsize=12)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.25, 0.5, 0.75, 1])
        ax.grid(color="#E6EDF3")
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Frequenza osservata")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.99, 0.92),
        frameon=False,
        ncol=3,
        fontsize=10,
    )
    fig.text(0.5, 0.103, "Probabilità prevista", ha="center")
    finish(
        fig,
        "calibrazione",
        "La diagonale indica calibrazione perfetta. Sono visibili le fasce "
        "di 10 punti percentuali con almeno 100 casi. Le tabelle le includono tutte.",
    )


def cost():
    tab = historical("paired_cost").query("span==3").set_index(["arm", "ref"])
    fig, ax = plt.subplots(figsize=(11.6, 5.0))
    fig.subplots_adjust(left=0.235, right=0.69, top=0.78, bottom=0.24)
    fig.text(
        0.017, 0.93, "Costo e regret   /   differenze sulle stesse origini", size=17, weight="bold"
    )
    fig.text(
        0.017,
        0.847,
        "Migliaia di wei per gas   •   media e intervallo al 95% su blocchi di tre giorni UTC",
        size=11,
        color="#405871",
    )
    ax.axvline(0, color=INK, lw=1)
    pairs = [(m, "kairos") for m in ("first", *ARMS)] + [
        ("tcn", "base"),
        ("activity", "tcn"),
        ("activity", "base"),
    ]
    names = []
    for j, (arm, ref) in enumerate(pairs):
        row = tab.loc[(arm, ref)]
        names.append(f"{LABELS[arm]} − {LABELS.get(ref, 'KAIROS')}")
        v, lo, hi = np.array([row.delta, row.lo, row.hi]) / 1e3
        ax.errorbar(
            v, j, xerr=[[v - lo], [hi - v]], fmt="o", color=COLORS[arm], capsize=4, lw=2.2, ms=6
        )
        ax.text(
            1.04,
            j,
            f"{v:+.1f}     [{lo:+.1f}, {hi:+.1f}]".replace(", ", "  a  ").replace(".", ","),
            va="center",
            transform=ax.get_yaxis_transform(),
            fontsize=10,
        )
    ax.set_yticks(range(len(pairs)), names)
    ax.set_ylim(len(pairs) - 0.5, -0.5)
    ax.axhline(3.5, color="#BDCAD5", lw=1)
    ax.grid(axis="x", color="#E1E9F0")
    ax.set_axisbelow(True)
    ax.set_xlabel("← costo inferiore                            costo superiore →")
    finish(
        fig,
        "costo",
        "Ogni riga sottrae il secondo metodo dal primo. Il prezzo dell’oracolo "
        "è comune e si cancella nella differenza di regret.",
    )


if __name__ == "__main__":
    errors()
    calibration()
    cost()
