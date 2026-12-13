"""Generate study curves from the audited aggregate CSV files."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluate import OUT


def main():
    hist = pd.read_csv(OUT / "loss_by_epoch.csv")
    score = pd.read_csv(OUT / "decision_table.csv")
    red = "#b54927"
    blue = "#14687a"
    fig, axes = plt.subplots(3, 2, figsize=(11, 9.5), sharex="col", layout="constrained")
    for j, arch in enumerate(("mlp", "activity")):
        ax = axes[:, j]
        ax[0].set_title("MLP" if j == 0 else "TCN con attività", loc="left", weight="bold")
        for seed, color, marker in ((2026, blue, "o"), (2027, red, "s")):
            h = hist[(hist.window == "full") & (hist.arch == arch) & (hist.seed == seed)]
            ax[0].plot(h.epoch, h.loss, color=color, alpha=0.9, label=f"Seme {seed}")
            x = score[
                (score.window == "full")
                & (score.arch == arch)
                & (score.seed == seed)
                & (score.role == "validation")
            ].sort_values("epochs")
            ax[1].plot(x.epochs, x.mean_crps, color=color, marker=marker, markersize=4)
            ax[2].plot(x.epochs, x.e018_delta_wei / 1000, color=color, marker=marker, markersize=4)
            ax[2].fill_between(
                x.epochs, x.e018_lo_wei / 1000, x.e018_hi_wei / 1000, color=color, alpha=0.13
            )
        ax[2].axhline(0, color="#555", lw=0.8)
        ax[2].set_xlabel("Epoche")
        ax[2].set_xticks([18, 30, 50, 100, 150, 200])
        ax[0].legend(frameon=False, loc="upper right")
    for i, label in enumerate(
        (
            "Loss di training",
            "CRPS media di validazione",
            "Δ costo vs 18 epoche\n(migliaia di wei/gas)",
        )
    ):
        axes[i, 0].set_ylabel(label)
        ylims = [ax.get_ylim() for ax in axes[i]]
        for ax in axes[i]:
            ax.set_ylim(min(y[0] for y in ylims), max(y[1] for y in ylims))
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Epoche a storico completo", x=0.055, ha="left", fontsize=17, weight="bold")
    fig.savefig(OUT / "curve_epoche.png", dpi=160)
    plt.close(fig)
    # Absolute validation and historical costs have different base-fee levels.
    # Pair against full history within role to keep the effects on the same axis.
    cs = pd.read_csv(OUT / "history_contrasts.csv")
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.2), sharex=True, sharey=True, layout="constrained"
    )
    for ax, role, title in zip(
        axes, ("validation", "testing"), ("Validazione", "Replay storico"), strict=True
    ):
        ax.set_title(title, loc="left", weight="bold")
        y = 0
        labels = []
        for arch in ("mlp", "activity"):
            for budget in ("18_epochs", "10404_updates"):
                d = cs[
                    (cs.arch == arch)
                    & (cs.role == role)
                    & (cs.budget == budget)
                    & (cs.larger == "full")
                ].set_index("smaller")
                for i, (w, c) in enumerate((("30d", blue), ("90d", red))):
                    v = d.loc[w]
                    # Orient as short window minus full.
                    x, lo, hi = -v.delta_wei / 1000, -v.hi_wei / 1000, -v.lo_wei / 1000
                    ax.plot([lo, hi], [y + i * 0.32, y + i * 0.32], color=c, lw=1.5)
                    ax.scatter([x], [y + i * 0.32], s=22, color=c, label=w if y == 0 else None)
                labels.append(
                    ("MLP" if arch == "mlp" else "TCN")
                    + " · "
                    + ("18 ep." if budget == "18_epochs" else "10.404 passi")
                )
                y += 1
        ax.set_yticks(np.arange(4) + 0.16, labels)
        ax.axvline(0, color="#555", lw=0.8)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xlabel("Finestra breve meno intera (migliaia di wei/gas)")
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, loc="best")
    fig.suptitle(
        "Effetto della finestra di training · IC appaiati al 95%", x=0.04, ha="left", weight="bold"
    )
    fig.savefig(OUT / "finestre.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
