"""Confronto descrittivo rolling in fasce di fullness del parent fissate sul training."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.paper_timing_cohort import load_paper_blocks, paper_origins
from experiments.math_exp.control_exp.paper_timing_metrics import timing_metrics


def write_regimes(blocks, out):
    """Confronta le azioni già congelate nelle tre fasce X<=q1, q1<X<=q2, X>q2."""
    out = Path(out)
    selection = json.loads((out / "selection.json").read_text())
    model, objective = selection["model"], selection["objective"]
    x = 2 * (blocks.gas_used / blocks.gas_limit).to_numpy()
    training = paper_origins(blocks, "training")[::3]
    cuts = np.quantile(x[training], [1 / 3, 2 / 3])
    if not 0 <= cuts[0] < cuts[1] <= 2:
        raise ValueError("Terzili di training degeneri")
    policies = {
        "selected": f"{model}_{objective}_rolling",
        "unconditional": f"unconditional_{objective}_rolling",
        "kairos": "kairos_published_rolling",
    }
    fee_columns = [f"base_plus_{i}_wei" for i in range(1, 6)]
    records = []
    for role in ("validation", "testing"):
        rows = paper_origins(blocks, role)
        decisions = pd.read_parquet(
            out / f"decisions_{role}.parquet",
            columns=["parent_height", *fee_columns, *policies.values()],
        )
        if not np.array_equal(decisions.parent_height.to_numpy(), blocks.block_number.iloc[rows]):
            raise ValueError(f"{role}: le decisioni non corrispondono ai parent ufficiali")
        fees = decisions[fee_columns].to_numpy()
        band = np.searchsorted(cuts, x[rows], side="left")
        for i, name in enumerate(("bassa", "media", "alta")):
            take = band == i
            record = dict(
                role=role,
                band=name,
                n=int(take.sum()),
                q1_train=cuts[0],
                q2_train=cuts[1],
                mean_parent_x=x[rows][take].mean(),
                model=model,
                objective=objective,
            )
            for label, column in policies.items():
                actions = decisions.loc[take, column].to_numpy()
                scores = timing_metrics(fees[take], actions)
                for metric in ("accuracy_pct", "savings_pct"):
                    record[f"{label}_{metric}"] = scores[metric]
                record[f"{label}_first_offset_pct"] = 100 * np.mean(actions == 1)
                record[f"{label}_last_offset_pct"] = 100 * np.mean(actions == 5)
            for ref in ("unconditional", "kairos"):
                for metric in ("savings", "accuracy"):
                    record[f"delta_{metric}_vs_{ref}_pp"] = (
                        record[f"selected_{metric}_pct"] - record[f"{ref}_{metric}_pct"]
                    )
            records.append(record)
    result = pd.DataFrame(records)
    result.to_csv(out / "regimes.csv", index=False)
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    regimes = write_regimes(load_paper_blocks(root), root / "outputs/control_exp/paper_timing_ml")
    print(regimes.to_string(index=False))
