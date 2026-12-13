"""Insert verified numeric tables into the Italian report, or check an existing rendering."""

import argparse
import json

import pandas as pd

from .evaluate import OUT, ROOT

REPORT = ROOT / "docs/math_dev/epoche_e_storico.md"
START = "<!-- tables -->"
END = "<!-- end tables -->"
ARCH = {"mlp": "MLP", "activity": "TCN con attività"}
ROLES = {"validation": "Validazione", "testing": "Storico"}


def it(number, digits=0, signed=False):
    spec = "+" if signed else ""
    return format(number, f"{spec},.{digits}f").translate(str.maketrans(",.-", ".,−"))


def interval(mean, lo, hi):
    return f"{it(mean, signed=True)} [{it(lo, signed=True)}, {it(hi, signed=True)}]"


def tables():
    s = pd.read_csv(OUT / "decision_table.csv")
    full = s[s.window == "full"]
    short = pd.read_csv(OUT / "history_contrasts.csv")
    selected = s[s.selected].sort_values("role", ascending=False)
    lines = [
        "## Risultati per checkpoint",
        "",
        "Ogni Δ è candidato meno riferimento, in wei/gas. Un valore negativo indica "
        "un risparmio. Costo e regret assoluti nella prima tabella sono in milioni "
        "di wei/gas (Mwei/gas).",
        "",
        "| Configurazione selezionata | Coorte | Costo | Regret | Primo minimo | Δ "
        "contro KAIROS [IC 95%] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in selected.itertuples():
        desc = f"{ARCH[row.arch]}, {row.window}, {it(row.epochs, 2)} ep."
        ci = interval(row.kairos_delta_wei, row.kairos_lo_wei, row.kairos_hi_wei)
        lines.append(
            f"| {desc} | {ROLES[row.role]} | {it(row.cost_wei / 1e6, 6)} | "
            f"{it(row.regret_wei / 1e6, 6)} | {it(100 * row.accuracy, 3)}% | {ci} |"
        )
    lines += [
        "",
        "### Più epoche sugli stessi dati",
        "",
        "Seme di riferimento 2026. La loss è la media pesata dei minibatch "
        "dell’epoca. CRPS e RMSE qui riassumono le quattro fullness future della "
        "legge del kernel in validazione. L’RMSE aggregato è la radice della media "
        "dei quattro MSE. Gli IC confrontano gli stessi parent con il checkpoint a "
        "18 della propria rete.",
        "",
        "| Rete | Ep. | Loss | CRPS | RMSE | Δ vs 18 validazione [IC 95%] | Δ vs 18 "
        "storico [IC 95%] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (arch, epoch), pair in full[full.seed == 2026].groupby(["arch", "epochs"], sort=False):
        a, b = [pair[pair.role == role].iloc[0] for role in ROLES]
        va = interval(a.e018_delta_wei, a.e018_lo_wei, a.e018_hi_wei)
        te = interval(b.e018_delta_wei, b.e018_lo_wei, b.e018_hi_wei)
        lines.append(
            f"| {ARCH[arch]} | {int(epoch)} | {it(a.train_loss, 5)} | "
            f"{it(a.mean_crps, 5)} | {it(a.kernel_pooled_rmse, 5)} | {va} | {te} |"
        )
    lines += [
        "",
        "![Loss per epoca, CRPS e costo di "
        "validazione](../../outputs/control_exp/epoch_history/curve_epoche.png)",
        "",
        "### Quantità di storico",
        "",
        "Tutte le finestre terminano al medesimo parent. A 18 epoche, 30 giorni "
        "(215.334 parent) comportano 1.908 aggiornamenti, 90 giorni (645.532 "
        "parent) ne comportano 5.688 e il training completo ne comporta 10.404. Il "
        "budget alternativo ferma le finestre corte esattamente all’aggiornamento "
        "10.404, anche a epoca parziale. Le ultime righe della loro curva "
        "distinguono la loss della frazione di epoca. Il confronto include "
        "l’effetto congiunto di un diverso periodo di osservazione e della ristima "
        "di codebook, normalizzazione e kernel.",
        "",
        "| Rete | Budget | Storico completo meno | Δ validazione [IC 95%] | Δ storico [IC 95%] |",
        "|---|---|---|---:|---:|",
    ]
    for (arch, budget, smaller), pair in short[short.larger == "full"].groupby(
        ["arch", "budget", "smaller"], sort=False
    ):
        a, b = [pair[pair.role == role].iloc[0] for role in ROLES]
        budget = "18 epoche" if budget == "18_epochs" else "10.404 passi"
        lines.append(
            f"| {ARCH[arch]} | {budget} | {smaller[:-1]} giorni | "
            f"{interval(a.delta_wei, a.lo_wei, a.hi_wei)} | "
            f"{interval(b.delta_wei, b.lo_wei, b.hi_wei)} |"
        )
    lines += [
        "",
        "![Differenza fra finestre brevi e "
        "intera](../../outputs/control_exp/epoch_history/finestre.png)",
        "",
        "### Dalla previsione alla decisione",
        "",
        "Passaggio da 18 a 200 epoche, seme 2026, storico completo. La cella è la "
        "coppia di ranghi dei quantili nel quartile di prezzo iniziale. Le soglie "
        "vengono riapprese a ciascun checkpoint. Il margine relativo è (valore "
        "atteso dell’attesa − prezzo noto) / prezzo noto. La tabella usa il valore "
        "assoluto della sua variazione alla prima opportunità, in punti "
        "percentuali. Un cambio di blocco comprende anche divergenze dopo una prima "
        "attesa condivisa.",
        "",
        "| Rete | Coorte | Cella cambiata | Δ assoluto medio del margine (pp) | "
        "Prima azione cambiata | Blocco cambiato | Meno caro / più caro |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in full[(full.epochs == 200) & (full.seed == 2026)].itertuples():
        lines.append(
            f"| {ARCH[row.arch]} | {ROLES[row.role]} | {it(row.changed_cells)} | "
            f"{it(100 * row.mean_abs_margin_shift, 3)} | "
            f"{it(row.first_action_changed)} | {it(row.offset_changed)} | "
            f"{it(row.cheaper)} / {it(row.dearer)} |"
        )
    lines += ["", "### Verifica della baseline e delle risorse", ""]
    for role, name in ROLES.items():
        audit = json.loads((OUT / f"audit_{role}.json").read_bytes())
        diffs = [
            json.loads((OUT / f"full/{a}/s2026/e018_{role}/manifest.json").read_bytes())
            for a in ARCH
        ]
        assert all(
            m["archive_different_offsets"] == 0 and m["archive_different_cells"] == 0 for m in diffs
        )
        assert audit["native_rolling_offset_mismatches"] == 0
        lines += [
            f"- {name}. Per entrambi i Bellman a 18 epoche coincidono tutte le celle "
            f"iniziali e tutti gli offset sulle {it(audit['n'])} origini. Anche "
            "tutte le decisioni della cascata KAIROS ricalcolata dalle quattro "
            "teste native coincidono. Le verifiche appaiano altezza, timestamp e "
            "cinque fee intere."
        ]
    prefix_records = []
    for role in ROLES:
        checked = json.loads((OUT / f"verification_{role}.json").read_bytes())
        assert len(checked) == 28 and all(len(m["sample"]) == 3 for m in checked)
        prefix_records.extend(v for m in checked for v in m["sample"])
    max_signal = max(v["max_abs_signal_difference"] for v in prefix_records)
    max_margin = max(v["max_abs_relative_margin_difference"] for v in prefix_records)
    lines += [
        "",
        f"Il controllo indipendente su {len(prefix_records)} coppie origine–checkpoint "
        "ricalcola i segnali dai soli 20 header visibili a ciascuna delle quattro decisioni "
        "possibili prima della deadline. Gli offset e le fee scelte coincidono. "
        f"Scarto massimo dei segnali {max_signal:.2e}, del margine relativo {max_margin:.2e}. "
        "[Controlli sui prefissi in validazione]"
        "(../../outputs/control_exp/epoch_history/verification_validation.json) · "
        "[Controlli sui prefissi storici]"
        "(../../outputs/control_exp/epoch_history/verification_testing.json)",
    ]
    res = pd.read_csv(OUT / "resources.csv")
    lines += [
        "",
        "CPU con due thread Torch per fit, PyTorch 2.7.1. CUDA e MPS risultavano "
        "indisponibili nel processo di esecuzione. Tempi trascorsi di addestramento "
        "sullo storico completo con processi concorrenti, esclusa la preparazione. "
        "Il picco RSS è per processo.",
        "",
        "| Rete | Seme | Epoche | Aggiornamenti | Minuti | Picco RSS (GB decimali) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in res[res.window == "full"].itertuples():
        lines.append(
            f"| {ARCH[r.arch]} | {r.seed} | 200 | {it(r.updates)} | "
            f"{it(r.epoch_seconds / 60, 1)} | {it(r.peak_rss_bytes / 1e9, 2)} |"
        )
    return "\n".join(lines)


def main(check):
    original = REPORT.read_text()
    before, after = original.split(START)
    if END in after:
        after = after.split(END)[1]
    result = before + START + "\n\n" + tables() + "\n\n" + END + after
    if check:
        assert result == original, "Published report tables differ from checked CSVs"
    else:
        REPORT.write_text(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
