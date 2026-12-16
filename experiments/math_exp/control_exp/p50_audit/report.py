"""Generate Markdown and one A4 report from the same tables and Italian text."""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
NAME = "KAIROS_P50"
STRATEGIES = [f"K{i}" for i in range(0, 151, 25)]
RAMPS = ["rise_3_30m", "rise_10_100m", "rise_30_300m", "ramp_mix"]
LABEL = dict(zip(RAMPS, ["3→30", "10→100", "30→300", "Miscela"], strict=True))
LABEL.update({k: k[1:] + "%" for k in STRATEGIES})
LABEL.update(
    {"base": "MLP M4", "base_m3": "MLP M3", "base_m5": "MLP M5", "rolling_p50": "Rolling P50"}
)


def num(x, n=6, sign=False):
    if pd.isna(x):
        return "—"
    flag = "+" if sign else ""
    return f"{x:{flag},.{n}f}".translate(str.maketrans(".,-", ",.−"))


def diff(x, n=6):
    return num(x, n, True)


def interval(r, key, n=6):
    return diff(r[key + "_lo"], n) + " / " + diff(r[key + "_hi"], n)


def stats(r):
    return [
        num(r.inclusion_pct, 3),
        num(r.wait_blocks, 3),
        num(r.base_incl),
        num(r.tip_incl),
        num(r.cost_incl),
        num(r.spend_origin),
        num(r.pending_pct, 2),
        num(r.out_pct, 2),
    ]


def tables(dest):
    def read(name):
        return pd.read_csv(dest / (name + ".csv"))

    totals = read("risultati").set_index(["scenario", "policy"])
    ins = totals.loc["instant"]
    s = read("scorporo").set_index("gruppo")
    h = s.loc["totale"]
    c = read("confronti").set_index(["scenario", "left", "right"])
    g = read("strati").query("scenario=='instant'").set_index(["gruppo", "policy"])
    t = {}
    t["principali"] = (
        ["Policy", "H5 %", "Blocchi", "Base", "Tip", "Per incluso", "Per origine"],
        [
            [label, *stats(ins.loc[key])[:6]]
            for key, label in [
                ("K100", "Rolling P50"),
                ("M4", "Bellman M4"),
                ("K25", "Rolling 25%"),
                ("K0", "Rolling zero"),
            ]
        ],
    )
    t["replica"] = (
        ["Riferimento", "Origini", "H5 %", "Costo/incluso", "Blocchi", "Errore max"],
        [
            [
                LABEL[r.policy],
                num(r.paths, 0),
                num(100 * r.inclusion, 4),
                num(r.cost),
                num(r.wait, 4),
                num(r.max_error, 0),
            ]
            for r in read("replica").itertuples()
        ],
    )
    t["conto"] = (
        ["Stesse inclusioni comuni", "Massa", "Base", "Tip contata", "Totale"],
        [
            [
                label,
                num(h.massa, 2),
                num(h[k + "_base"]),
                num(0 if only else h[k + "_tip"]),
                num(h[k + ("_base" if only else "_tot")]),
            ]
            for label, k, only in [
                ("Rolling P50", "k", False),
                ("KAIROS solo base", "k", True),
                ("Bellman M4", "b", False),
            ]
        ],
    )
    t["delta"] = (
        ["Scarto per incluso comune", "Media", "IC 95% inferiore", "IC 95% superiore"],
        [
            [label, diff(h[k]), diff(h[k + "_lo"]), diff(h[k + "_hi"])]
            for k, label in [
                ("delta_base", "Base"),
                ("delta_tip", "Tip"),
                ("delta_totale", "Totale"),
                ("delta_solo_base", "Totale M4 meno sola base KAIROS"),
            ]
        ],
    )
    for tag, sc, names in [
        ("quote", "instant", STRATEGIES),
        ("original", "original", STRATEGIES + ["M4"] + RAMPS),
        ("ritardo", "delay_1", ["M4"] + RAMPS),
    ]:
        t[tag] = (
            [
                "Quota / piano",
                "H5 %",
                "Blocchi",
                "Base",
                "Tip",
                "Totale",
                "Spesa",
                "Pend. %",
                "Fuori %",
            ],
            [[LABEL.get(k, k), *stats(totals.loc[sc, k])] for k in names],
        )
    t["offerte"] = (
        [
            "Quota",
            "Grezza",
            "Media",
            "Mediana",
            "Tagli",
            "Zeri",
            "Arrotondate",
            "Stessa probabilità",
        ],
        [
            [
                LABEL[r.policy],
                num(r.raw_mean),
                num(r.mean),
                num(r.median),
                *[num(x, 0) for x in (r.clipped, r.zero, r.rounded, r.unchanged_hazard)],
            ]
            for r in read("offerte").itertuples()
        ],
    )
    train = read("support_priority_log").query("role=='train'")
    hist = read("support_history").query("split=='train' and day=='all'").set_index("tip_band")
    cells = (
        read("support_history_cells")
        .query("step==1")
        .groupby("tip_band")
        .enough_groups_parents.sum()
    )
    bands = [
        "Zero",
        "1–1.000",
        "1.001–100.000",
        "100.001–1 milione",
        ">1–10 milioni",
        ">10–100 milioni",
        ">100 milioni–1 miliardo",
        ">1 miliardo",
    ]
    t["supporto"] = (
        ["Fascia in wei/gas", "Interna H1", "History H1", "Parent", "Celle H1"],
        [
            [
                bands[i],
                f"{r.included}/{r.rows}",
                num(hist.at[r.tip_band, "y_h1"], 0) + "/" + num(hist.at[r.tip_band, "known_h1"], 0),
                num(hist.at[r.tip_band, "parents"], 0),
                str(cells[r.tip_band]) + "/4",
            ]
            for i, r in enumerate(train.itertuples())
        ],
    )
    selected = [(a, b) for a in ("instant", "delay_1") for b in ("ramp_mix", "rise_10_100m")]
    t["parita"] = (
        ["Scenario / confronto", "Δ H5", "Δ blocchi", "Δ costo", "IC 95% del costo", "Parità"],
        [
            [
                ("Subito" if sc == "instant" else "Ritardo") + " / " + LABEL[k],
                diff(r.inclusion_pct, 3),
                diff(r.wait_blocks, 3),
                diff(r.cost_incl),
                interval(r, "cost_incl"),
                "Sì" if r.status == "parita" else "No",
            ]
            for sc, k in selected
            for r in [c.loc[sc, "M4", k]]
        ],
    )
    t["servizio"] = (
        ["Rialzi", "Coppie", "Parità", "Solo inclusione", "Fuori soglia H5", "Dominio Bellman"],
        [],
    )
    t["limite"] = (["Scenario M4", "H5 minima %", "Minimo rolling", "Massimo ammesso"], [])
    submit = read("origini").submit_step
    assert submit.sum() == 40954 and len(submit) == 13141
    for sc, title in [("instant", "Immediati"), ("delay_1", "Ritardo"), ("original", "Original")]:
        u = c.loc[sc].reset_index()
        u = u[u.left.str.startswith("M") & u.right.str.startswith("K")]
        if sc != "original":
            t["servizio"][1].append(
                [
                    title,
                    len(u),
                    *[
                        (u.status == k).sum()
                        for k in ("parita", "solo_inclusione", "non_comparabile")
                    ],
                    (u.dominance == "sinistra").sum(),
                ]
            )
        r = totals.loc[sc, "M4"]
        rate = r.inclusion_pct - 0.1
        floor = 5 - (5 - submit.mean()) / (rate / 100)
        assert floor > r.wait_blocks + 0.25
        t["limite"][1].append([title, num(rate, 4), num(floor, 4), num(r.wait_blocks + 0.25, 4)])
    t["strati"] = (
        ["Gruppo", "N", *[f"{k} {v}" for k in ("K0", "K25", "K100", "M4") for v in ("%", "costo")]],
        [],
    )
    t["regimi"] = (
        ["Gruppo", "K25 fuori", "K100 fuori", "M4 fuori", "Massa", "Δ base", "Δ tip", "Δ totale"],
        [],
    )
    for group, r in s.iloc[1:].iterrows():
        a = g.loc[group]
        t["strati"][1].append(
            [
                group,
                num(r.n, 0),
                *[
                    x
                    for k in ("K0", "K25", "K100", "M4")
                    for x in (num(a.at[k, "inclusion_pct"], 2), num(a.at[k, "cost_incl"], 5))
                ],
            ]
        )
        t["regimi"][1].append(
            [
                group,
                *[num(a.at[k, "out_pct"], 2) for k in ("K25", "K100", "M4")],
                num(r.massa, 2),
                diff(r.delta_base),
                diff(r.delta_tip),
                diff(r.delta_totale),
            ]
        )
    t["tempi"] = (
        ["Quota / piano", "H1", "H2", "H3", "H4", "H5", "Secondi", "Dal submit", "Fine"],
        [
            [
                LABEL.get(k, k),
                *[num(r[f"h{i}_pct"], 2) for i in range(1, 6)],
                num(r.seconds, 2),
                num(r.seconds_submit, 2),
                num(r.censored_blocks, 3),
            ]
            for k in STRATEGIES + ["M4"] + RAMPS
            for r in [ins.loc[k]]
        ],
    )
    w = c.loc["instant", "K0", "K100"]
    daily = read("delta_giorni").query("scenario=='instant' and left=='K0' and right=='K100'")
    t["zero"] = (
        ["Zero meno P50", "Scarto", "IC 95%", "20 luglio", "21 luglio"],
        [
            [label, diff(w[k], n), interval(w, k, n), *[diff(x, n) for x in daily[k]]]
            for label, k, n in [
                ("Inclusione, punti", "inclusion_pct", 3),
                ("Blocchi per incluso", "wait_blocks", 3),
                ("Costo per incluso", "cost_incl", 6),
                ("Spesa per origine", "spend_origin", 6),
                ("Blocchi fino a fine", "censored_blocks", 3),
            ]
        ],
    )
    t["contrasti"] = (
        ["M4 meno rolling", "Δ H5", "Δ attesa", "Δ costo", "IC 95% del costo"],
        [
            [
                LABEL[k],
                diff(r.inclusion_pct, 3),
                diff(r.wait_blocks, 3),
                diff(r.cost_incl),
                interval(r, "cost_incl"),
            ]
            for k in STRATEGIES
            for r in [c.loc["instant", "M4", k]]
        ],
    )
    appendix = []
    for sc, title in [("instant", "rialzi immediati"), ("delay_1", "rialzi in ritardo")]:
        sweep = totals.loc[sc].dropna(subset=["M_gwei"])
        assert len(sweep) == 71
        for i in range(3):
            part = sweep.iloc[24 * i : 24 * i + 24]
            tag = sc + str(i)
            appendix.append(f"# Appendice   /   {i + 1} di 3 | Penalità con {title}")
            appendix.append(
                "Ogni riga usa le stesse 13.141 origini. M in gwei/gas è il terminale del "
                "solver. H5, nessun invio (NI) e pending (P) sono percentuali su tutte le "
                "origini. Attesa in blocchi per incluso. Base, tip e totale in gwei/gas per "
                "incluso. Spesa per origine. Fuori è la percentuale dei tentativi fuori "
                "supporto."
            )
            appendix.append("@" + tag)
            appendix.append(
                "~ I tre riferimenti M3, M4 e M5 valgono rispettivamente 3,459096960274, "
                "4,580902140595 e 5,702707320917 gwei/gas. Le altre penalità sono riportate "
                "fino al wei. I valori completi, le masse, i tempi e la distribuzione H1–H5 "
                "sono in risultati.csv. I delta con intervalli sono in confronti.csv."
            )
            t[tag] = (
                ["M", "H5 %", "Attesa", "Base", "Tip", "Totale", "Spesa", "NI %", "P %", "Fuori %"],
                [
                    [
                        k.replace("M=", "").replace(".", ","),
                        *stats(r)[:6],
                        num(r.no_submit_pct, 2),
                        *stats(r)[6:],
                    ]
                    for k, r in part.iterrows()
                ],
            )
    return t, appendix


def tex(s):
    s = str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    if s.startswith(("**Codice.", "**Archivi.", "**Consegna.", "**Specifica e protocollo.")):
        s = r"\raggedright " + s.replace("/", r"/\allowbreak{}")
    for ch, cmd in [("Δ", "Delta"), ("−", "-"), ("→", "rightarrow"), ("≥", "geq")]:
        s = s.replace(ch, "$" + ("" if cmd == "-" else "\\") + cmd + "$")
    return re.sub(r"\*\*(.*?)\*\*", r"\\textbf{\1}", s)


def render(dest):
    data, appendix = tables(dest)
    blocks = (HERE / "testo.md").read_text().strip().split("\n\n") + appendix
    md = []
    latex = [(HERE / "style.tex").read_text()]
    pages = 0
    for b in blocks:
        if b.startswith("# "):
            rubric, title = b[2:].split(" | ")
            md.append(
                ("# KAIROS | " if not pages else "## ")
                + title
                + (" · " + rubric if pages >= 14 else "")
            )
            if pages:
                latex.append(r"\clearpage")
            pages += 1
            latex.append(
                r"\tit{" + f"{pages:02}   /   " + tex(rubric.upper()) + "}{" + tex(title) + "}"
            )
        elif b.startswith("## "):
            md.append("#" + b)
            latex.append(r"\sub{" + tex(b[3:]) + "}")
        elif b.startswith("~ "):
            md.append("*" + b[2:].replace("*", "\\*") + "*")
            latex.append(r"\aside{" + tex(b[2:]) + "}")
        elif b.startswith("! "):
            md.append("> " + b[2:])
            latex.append(r"\key{" + tex(b[2:]) + "}")
        elif b.startswith("%"):
            tag = b[1:]
            md.append(f"![{tag}]({tag}.png)")
            latex.append(r"\par\noindent\includegraphics[width=\linewidth]{" + tag + r".pdf}\par")
        elif b.startswith("@"):
            head, rows = data[b[1:]]
            n = len(head)
            assert all(len(row) == n for row in rows)
            md.append(
                "\n".join(
                    "| " + " | ".join(map(str, row)) + " |"
                    for row in [head, ["---"] + ["---:"] * (n - 1), *rows]
                )
            )
            size = 10.1 if n < 9 else 9.45
            stretch = 1.88 if len(rows) > 20 else 1.42
            latex.append(
                r"\par\begingroup\fontsize{"
                + str(size)
                + r"}{11.2}\selectfont\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{"
                + str(stretch)
                + r"}\def\mytable{\begin{tabular}{l"
                + "r" * (n - 1)
                + r"}\rowcolor{ink}"
            )
            latex.append(
                " & ".join(r"\textcolor{white}{\bfseries " + tex(v) + "}" for v in head) + r"\\"
            )
            for row in rows:
                latex.append(
                    (r"\rowcolor{pale}" if row[0] in ("M4", "Bellman M4") else "")
                    + " & ".join(map(tex, row))
                    + r"\\"
                )
            latex.append(
                r"\end{tabular}}\setlength{\tabcolsep}{0pt}\sbox0{\mytable}"
                + r"\setlength{\tabcolsep}{\dimexpr(\linewidth-\wd0)/"
                + str(2 * n)
                + r"\relax}\rowcolors{2}{mist}{white}\mytable\par\endgroup"
            )
        else:
            md.append(b)
            latex.append(tex(b) + r"\par")
    latex.append(r"\end{document}")
    (dest / (NAME + ".md")).write_text("\n\n".join(md) + "\n")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "studio.tex"
        src.write_text("\n".join(latex))
        result = subprocess.run(
            [
                "pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-output-directory=" + tmp,
                "-jobname=" + NAME,
                str(src),
            ],
            text=True,
            errors="replace",
            cwd=dest,
            capture_output=True,
        )
        if result.returncode:
            print(result.stdout[-1600:])
            raise RuntimeError("LaTeX")
        log = (Path(tmp) / (NAME + ".log")).read_text(errors="replace")
        warnings = [
            line for line in log.splitlines() if "Overfull" in line or "Missing character" in line
        ]
        print("expected pages", pages, warnings[:12])
        (dest / (NAME + ".pdf")).write_bytes((Path(tmp) / (NAME + ".pdf")).read_bytes())
        assert not warnings
    verify_pdf(dest, pages)


def verify_pdf(dest, pages=20):
    import xml.etree.ElementTree as ET

    pdf = dest / (NAME + ".pdf")
    tree = ET.fromstring(subprocess.check_output(["pdftotext", "-bbox", pdf, "-"]))
    sheets = tree.findall(".//{*}page")
    assert len(sheets) == pages, len(sheets)
    for i, page in enumerate(sheets, 1):
        words = page.findall(".//{*}word")
        assert len(words) > 50 and abs(float(page.get("width")) - 595.28) < 0.1
        assert abs(float(page.get("height")) - 841.89) < 0.1
        for word in words:
            assert float(word.get("xMin")) > 34 and float(word.get("xMax")) < 561, (i, word.text)
            assert float(word.get("yMin")) > 12 and float(word.get("yMax")) < 827, (i, word.text)
    print("PASS PDF", len(sheets), "A4")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
