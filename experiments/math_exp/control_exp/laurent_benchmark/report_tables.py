"""Render and check the numerical tables of the Italian report against the July artifacts."""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path("outputs/control_exp/laurent_benchmark")
TEST = ROOT / "metrics/test"
REPORT = Path("docs/math_dev/report_benchmark_laurent.md")
KEYS = {
    "rolling_p50": "Rolling + P50",
    "bellman_ar_m4": "Bellman AR",
    "bellman_sequential_m4": "Bellman sequenziale",
    **{f"laurent_{a}": f"LBF strutturale {a}%" for a in (80, 90, 95, 99)},
    **{f"laurent_cal_{a}": f"LBF calibrato {a}%" for a in (80, 90, 95, 99)},
}
SCENARIOS = {
    "primary": "Primario",
    "age_reset": "Età dell’hash azzerata",
    "slot": "Rango, finestra del blocco",
    "catch_up": "Rango, recupero dei blocchi precedenti",
    "frozen": "Valutatore storico",
}


def fmt(x, digits=5):
    return f"{x:.{digits}f}".replace(".", ",")


def interval(row, scale=1, digits=5):
    values = [fmt(row[col] * scale, digits) for col in ("estimate", "lower", "upper")]
    return f"{values[0]} [{values[1]}, {values[2]}]"


def table(headers, rows):
    return "\n".join(
        "| " + " | ".join(row) + " |" for row in [headers, ["---"] * len(headers), *rows]
    )


def tables():
    primary = pd.read_csv(TEST / "summary.csv").query("scenario == 'primary'").set_index("key")
    levels, times = [], []
    for key, label in KEYS.items():
        r = primary.loc[key]
        levels.append(
            [
                label,
                fmt(100 * r.inclusion, 3),
                fmt(r.base_paid),
                fmt(r.priority_paid),
                fmt(r.paid),
                fmt(r.paid_if_included),
                fmt(r.objective),
                fmt(r.total_paid_eth, 6),
            ]
        )
        times.append(
            [
                label,
                fmt(100 * r.no_submit, 2),
                fmt(100 * r.pending, 3),
                fmt(r.step_submit_if_submitted, 3),
                fmt(r.submit_seconds, 2),
                fmt(r.step_include_if_included, 3),
                fmt(r.seconds_include_if_included, 2),
            ]
        )
    match = pd.read_csv(TEST / "matching.csv").query(
        "policy == 'bellman_ar_m4' and block == 'day' and family == 'cal'"
    )
    rules = json.loads((ROOT / "metrics/validation_matching.json").read_text())["rules"]
    rules = {
        r["scenario"]: r
        for r in rules
        if (r["model"], r["family"], r["sigma"]) == ("bellman_ar", "cal", 4)
    }
    comparisons = []
    for scenario, label in SCENARIOS.items():
        rule = rules[scenario]
        desc = f"α {rule['nearest'][-2:]}% più vicino"
        if rule["left"] is not None:
            left, right = rule["left"][-2:], rule["right"][-2:]
            desc = f"α {left}/{right}, {fmt(100 * rule['right_weight'], 2)}% su {right}"
        g = match[match.scenario.eq(scenario)].set_index("metric")
        comparisons.append(
            [
                label,
                desc,
                interval(g.loc["inclusion"], 100, 3),
                interval(g.loc["paid"]),
                interval(g.loc["objective"]),
            ]
        )
    bands = pd.read_csv(TEST / "paired_levels.csv").query(
        "scenario == 'primary' and block == 'day'"
    )
    contrasts = [
        ("rolling_origin_p50", "rolling_p50", "Quotare P50 all’origine, stesso timing rolling"),
        ("immediate_p50", "rolling_origin_p50", "Anticipare il submit, stessa P50"),
        ("bellman_ar_hold_opening", "immediate_p50", "Adottare la prima tip AR, mantenuta"),
        ("bellman_ar_m4", "bellman_ar_hold_opening", "Eseguire anche i rialzi AR"),
        (
            "bellman_ar_hold_opening",
            "laurent_99",
            "Prima tip AR mantenuta meno LBF strutturale 99%",
        ),
        ("bellman_ar_m4", "rolling_p50", "AR completo meno rolling + P50"),
    ]
    components = []
    for a, b, label in contrasts:
        g = bands[bands.policy.eq(a) & bands.reference.eq(b)].set_index("metric")
        components.append(
            [
                label,
                interval(g.loc["inclusion"], 100, 3),
                interval(g.loc["paid"]),
                interval(g.loc["objective"]),
            ]
        )
    ms = []
    for sigma in (3, 4, 5):
        for key, label in [("ar", "AR"), ("sequential", "Sequenziale")]:
            r = primary.loc[f"bellman_{key}_m{sigma}"]
            ms.append(
                [
                    label,
                    str(sigma),
                    fmt(100 * r.inclusion, 4),
                    fmt(r.paid),
                    fmt(r.objective),
                    fmt(r.objective_policy_M),
                ]
            )
    return {
        "levels": table(
            [
                "Strategia",
                "Inclusione (%)",
                "Base",
                "Priority",
                "Pagato",
                "Pagato se inclusa",
                "Obiettivo",
                "Totale atteso (ETH)",
            ],
            levels,
        ),
        "time": table(
            [
                "Strategia",
                "Mai inviata (%)",
                "Pending (%)",
                "Opportunità di submit",
                "Secondi al submit",
                "Blocco di inclusione",
                "Secondi all’inclusione",
            ],
            times,
        ),
        "matching": table(
            [
                "Valutatore",
                "Riferimento dalla validation",
                "Δ inclusione (pp)",
                "Δ pagato",
                "Δ obiettivo",
            ],
            comparisons,
        ),
        "contribution": table(
            ["Confronto appaiato", "Δ inclusione (pp)", "Δ pagato", "Δ obiettivo"], components
        ),
        "penalties": table(
            [
                "Bellman",
                "σ oltre la media",
                "Inclusione (%)",
                "Pagato",
                "Obiettivo a M comune",
                "Obiettivo al proprio M",
            ],
            ms,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    saved = REPORT.read_text()
    report = saved
    for name, value in tables().items():
        start, end = f"<!-- {name} -->", f"<!-- /{name} -->"
        before, inner = report.split(start)
        _, after = inner.split(end)
        report = f"{before}{start}\n\n{value}\n\n{end}{after}"
    if args.check:
        if report != saved:
            raise ValueError("Report tables differ from numerical artifacts")
    elif report != saved:
        staged = REPORT.with_suffix(".tmp")
        staged.write_text(report)
        staged.replace(REPORT)


if __name__ == "__main__":
    main()
