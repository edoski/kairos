"""Days and service-matched contrasts, with overlapping paths explicitly grouped."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from .policy import CFG, OUT


def draw():
    raw = pd.read_csv(OUT / "frontiera.csv")
    samples = raw.query("split=='test' and level=='M4' and policy in ['B','C','D']")
    assert len(samples) == 36
    matched = pd.read_csv(OUT / "appaiati.csv").query(
        "kind=='matched' and comparator=='A' and metric=='paid_if_included' and seed==43"
    )
    ink, immediate, delayed = "#143757", "#137E71", "#AB4A25"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.72, bottom=0.29, wspace=0.31)
    fig.text(
        0.045,
        0.895,
        "Giorni di training e confronti a servizio simile",
        fontsize=19,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.045,
        0.823,
        "Test di sviluppo  ·  11.928 origini  ·  history  ·  importi in gwei/gas per incluso",
        color=ink,
        fontsize=11,
    )
    left.set_title("M4  ·  politiche B, C e D", loc="left", color=ink, weight="bold")
    right.set_title("Miscele meno Bellman  ·  seed 43", loc="left", color=ink, weight="bold")
    for j, (scenario, color, label) in enumerate(
        [("instant", immediate, "Immediato"), ("delay_1", delayed, "Ritardo di un blocco")]
    ):
        sub = samples[samples.scenario == scenario]
        values = sub.groupby("days").paid_if_included
        assert values.nunique().max() == 1
        series = values.first()
        left.plot(series.index, series, "o-", color=color, lw=2, ms=7)
        left.text(3, series.iloc[0] + 0.0007, label, color=color, fontsize=10)
        for k, arm in enumerate("BCD"):
            r = matched[(matched.scenario == scenario) & (matched.policy == arm)].iloc[0]
            y = 2 - k + 0.13 * (-1) ** j
            right.plot([r.lower, r.upper], [y, y], color=color, lw=3)
            right.plot(
                r.delta, y, "o", color=color, mfc=color if r.comparable else "white", ms=7, mew=1.5
            )
            right.text(
                r.delta + 0.00037,
                y,
                f"{r.delta:+.5f}".replace(".", ","),
                color=color,
                va="center",
                fontsize=10,
            )
    left.set_xticks(CFG["days"])
    left.set_xlabel("Giorni fino al 18 luglio", color=ink, labelpad=9)
    left.set_ylim(0.137, 0.148)
    left.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", ",")))
    right.set_yticks([2, 1, 0], ["B", "C", "D"])
    right.set_ylim(-0.48, 2.52)
    right.set_xlim(-0.011, -0.0039)
    right.set_xticks([-0.01, -0.008, -0.006, -0.004])
    right.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", ",")))
    right.set_xlabel("Differenza di pagamento e IC 95%", color=ink, labelpad=9)
    for ax in (left, right):
        ax.grid(color="#DEE5EC", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=ink)
    fig.text(
        0.045,
        0.108,
        "A sinistra coincidono le tre politiche e i due seed. "
        "A destra ogni miscela è fissata in validazione sul target di A.",
        fontsize=10,
        color=ink,
    )
    fig.text(
        0.045,
        0.055,
        "I cerchi vuoti superano la tolleranza di servizio. "
        "Gli intervalli di confidenza più stretti sono coperti dal simbolo.",
        fontsize=10,
        color=ink,
    )
    fig.savefig(OUT / "curva_giorni.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw()
