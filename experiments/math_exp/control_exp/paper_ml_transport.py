"""Diagnostica del trasporto dei cinque prezzi relativi dei donatori, su sola validation."""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.math_exp.control_exp.paper_ml_paths import fee_paths
from experiments.math_exp.control_exp.paper_timing_cohort import load_paper_blocks, paper_origins
from kairos.temporal import _forming_child_base_fee


def _integer_child(base, gas, limit):
    # L'aritmetica Python a precisione arbitraria evita overflow nei prodotti in wei.
    # fromiter solleva OverflowError se la singola fee finale non entra in int64.
    return np.fromiter(
        (
            _forming_child_base_fee(int(b), int(g), int(lim))
            for b, g, lim in zip(base, gas, limit, strict=True)
        ),
        dtype=np.int64,
        count=len(base),
    )


def transport_check(blocks):
    """Stessi quattro rapporti di utilizzo del gas, nuovi B1 e gas limit del parent.

    Donatori uniformi fra le origini di training a passo tre; destinatari uniformi
    fra i parent di validation. Entrambe le estrazioni sono senza reinserimento.
    Le colonne *_ratio_error misurano scarti in unità di B1, sugli offset da 2 a K.
    """
    train = paper_origins(blocks, "training")[::3]
    valid = paper_origins(blocks, "validation")
    rng = np.random.default_rng(2026)
    n = 65_536
    donors = rng.choice(train, n, replace=False)
    receivers = rng.choice(valid, n, replace=False)
    if donors.max() + 5 >= receivers.min():
        raise ValueError("Donatori e destinatari richiedono periodi disgiunti")

    used, limit, base = (
        blocks[col].to_numpy() for col in ("gas_used", "gas_limit", "base_fee_per_gas")
    )
    donor_fees = fee_paths(blocks, donors)
    rec_limit = limit[receivers]
    current = _integer_child(base[receivers], used[receivers], rec_limit)
    repriced = [current]
    for j in range(1, 5):
        h = donors + j
        if not np.array_equal(_integer_child(base[h], used[h], limit[h]), donor_fees[:, j]):
            raise ValueError("Ricorrenza EIP-1559 disallineata nei blocchi donatori")
        # Stessa convenzione del simulatore, gas intero più vicino, a parità al pari.
        hypothetical = np.rint((used[h] / limit[h]) * rec_limit).astype(np.int64)
        if np.any((hypothetical < 0) | (hypothetical > rec_limit)):
            raise ValueError("Il gas trasportato supera il supporto fisico")
        current = _integer_child(current, hypothetical, rec_limit)
        repriced.append(current)

    repriced = np.column_stack(repriced)
    old_ratio = donor_fees / donor_fees[:, [0]]
    new_ratio = repriced / repriced[:, [0]]
    records = []
    for k in range(2, 6):
        old = donor_fees[:, :k].argmin(axis=1)
        new = repriced[:, :k].argmin(axis=1)
        diff = new_ratio[:, 1:k] - old_ratio[:, 1:k]
        mindiff = new_ratio[:, :k].min(axis=1) - old_ratio[:, :k].min(axis=1)
        records.append(
            dict(
                role="validation",
                seed=2026,
                horizon=k,
                pairs=n,
                changed_first_min_count=np.count_nonzero(old != new),
                changed_first_min_pct=100 * np.mean(old != new),
                mean_signed_ratio_error=diff.mean(),
                mean_abs_ratio_error=np.abs(diff).mean(),
                p99_abs_ratio_error=np.quantile(np.abs(diff), 0.99),
                max_abs_ratio_error=np.abs(diff).max(),
                mean_abs_min_ratio_error=np.abs(mindiff).mean(),
            )
        )
    return pd.DataFrame(records)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    output = root / "outputs/control_exp/paper_timing_ml/transport.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    table = transport_check(load_paper_blocks(root))
    table.to_csv(output, index=False)
    print(table.to_string(index=False))
