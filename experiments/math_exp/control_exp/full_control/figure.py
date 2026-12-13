"""Discrete paid-cost versus reliability points on the two external evaluators."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

BLUE = "#176985"
ORANGE = "#B85122"
GREEN = "#21714F"
PURPLE = "#7B4090"
INK = "#283442"


def plot(dest):
    dest = Path(dest)
    frontier = pd.read_csv(dest / "frontier.csv")
    paired = pd.read_csv(dest / "paired.csv")
    matched = paired.loc[
        (paired.kind == "matched")
        & (paired.candidate == "activity")
        & (paired.comparator == "rise_30_300m")
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), height_ratios=(1.0, 1.24))
    fig.subplots_adjust(left=0.085, right=0.973, bottom=0.17, top=0.8, hspace=0.48, wspace=0.23)
    fig.suptitle(
        "Costo pagato e inclusione entro cinque blocchi",
        x=0.085,
        ha="left",
        y=0.985,
        fontsize=22,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.085,
        0.926,
        "Ethereum · 20–21 luglio 2026 UTC · 13.141 origini comuni · replay retrospettivo",
        fontsize=12,
        color=INK,
    )
    items = [
        ("TCN con attività", "o", BLUE),
        ("MLP 64×4", "+", INK),
        ("KAIROS + P50", "s", GREEN),
        ("Rampa", "^", ORANGE),
        ("Miscela delle rampe", "D", PURPLE),
    ]
    legend = [
        Line2D(
            [],
            [],
            linestyle="",
            marker=marker,
            markersize=8,
            markeredgecolor=color,
            markeredgewidth=1.6,
            markerfacecolor="none" if marker == "o" else color,
            label=label,
        )
        for label, marker, color in items
    ]
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.08, 0.912),
        frameon=False,
        ncol=5,
        handletextpad=0.3,
        columnspacing=1.7,
    )
    for col, (name, title) in enumerate(
        (("history", "Principale · history"), ("original", "Sensibilità · original"))
    ):
        data = frontier.loc[frontier.evaluator == name].set_index("policy")
        matched_rows = matched.loc[matched.evaluator == name].set_index("metric")
        mix = (
            100 * matched_rows.at["inclusion", "right"],
            matched_rows.at["paid_if_included", "right"],
        )
        top, detail = axes[:, col]
        for ax in (top, detail):
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#A3ADB4")
            ax.grid(color="#E0E5E8", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=9, colors=INK)
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            for policy, row in data.iterrows():
                if policy == "rolling_legacy_p50":
                    continue
                if policy.startswith("activity"):
                    ax.scatter(
                        100 * row.inclusion,
                        row.paid_if_included,
                        s=90,
                        marker="o",
                        facecolor="none",
                        edgecolor=BLUE,
                        linewidth=1.6,
                        zorder=5,
                    )
                elif policy.startswith("base"):
                    ax.scatter(
                        100 * row.inclusion,
                        row.paid_if_included,
                        s=39,
                        marker="+",
                        color=INK,
                        linewidth=1.4,
                        zorder=6,
                    )
                elif policy.startswith("rise_"):
                    ax.scatter(
                        100 * row.inclusion,
                        row.paid_if_included,
                        s=73,
                        marker="^",
                        color=ORANGE,
                        zorder=4,
                    )
                elif policy == "rolling_p50":
                    ax.scatter(
                        100 * row.inclusion,
                        row.paid_if_included,
                        s=67,
                        marker="s",
                        color=GREEN,
                        zorder=4,
                    )
            ax.scatter(*mix, s=71, marker="D", color=PURPLE, zorder=4)
            if col == 0:
                ax.set_ylabel("Costo per incluso (gwei/gas)", fontsize=10)
        top.set_title(title, fontsize=14, fontweight="bold", color=INK, loc="left", pad=9)
        top.set_xlim(80, 100.3)
        top.set_xticks([80, 85, 90, 95, 100])
        top.set_ylim(0.11, 0.245)
        top.set_yticks([0.12, 0.15, 0.18, 0.21, 0.24])
        detail.set_title(
            "Dettaglio ad alta affidabilità", fontsize=12, fontweight="bold", loc="left", color=INK
        )
        detail.set_ylim(0.118, 0.178)
        detail.set_yticks([0.12, 0.13, 0.14, 0.15, 0.16, 0.17])
        detail.set_xlim((97.52, 99.70) if col == 0 else (94.50, 98.33))
        detail.xaxis.set_major_locator(MaxNLocator(5))
        detail.set_xlabel("Inclusione entro la deadline (%)", fontsize=10)
        tags = [
            ("rise_3_30m", "3→30", (5, -1)),
            ("rise_10_100m", "10→100", (6, 4)),
            ("rise_30_300m", "30→300", (-6, 8)),
            ("activity", "M3, M4", (-8, -15)),
            ("activity_m5", "M5", (10, 5)),
        ]
        for policy, label, off in tags:
            row = data.loc[policy]
            detail.annotate(
                label,
                (100 * row.inclusion, row.paid_if_included),
                xytext=off,
                textcoords="offset points",
                ha="right" if off[0] < 0 else "left",
                color=INK,
                fontsize=9,
            )
        detail.annotate(
            "Miscela",
            mix,
            xytext=(9, 1),
            textcoords="offset points",
            va="center",
            color=PURPLE,
            fontsize=9,
        )
    fig.text(
        0.085,
        0.043,
        "M3/M4/M5 indicano i tre valori della penalità. Le rampe sono in milioni di wei/gas.\n"
        "Cerchi e croci sovrapposti indicano TCN e MLP alla stessa scala grafica. "
        "Il rombo usa i pesi di validation.",
        fontsize=10,
        color=INK,
        linespacing=1.5,
    )
    fig.savefig(dest / "frontiera.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(Path("outputs/control_exp/full_control/test"))
