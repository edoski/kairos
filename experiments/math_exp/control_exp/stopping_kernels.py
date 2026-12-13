"""Timing a cinque blocchi con i kernel di fullness congelati del replay del paper."""

import csv
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import betainc, betaincinv, expit, logit, stdtr, stdtrit

from experiments.math_exp.control_exp.paper_beta_fit import BetaFit
from experiments.math_exp.control_exp.paper_timing_metrics import rolling_offsets
from experiments.math_exp.control_exp.paper_timing_policy import (
    FullnessFit,
    _logit_share,
    _next_fee,
)


def archived_fits(root):
    """Nessuna ristima. La correzione della sola intercetta è un controllo separato."""
    directory = root / "outputs/control_exp"
    with (directory / "paper_timing/student_fit.csv").open() as stream:
        student = {}
        for row in csv.DictReader(stream):
            name = row.pop("specification")
            student[name] = FullnessFit(**{key: float(value) for key, value in row.items()})
    beta = json.loads((directory / "paper_timing_beta/beta_manifest.json").read_text())["fits"]
    calibrated = json.loads(
        (directory / "paper_timing/student_calibration_manifest.json").read_text()
    )
    fits = {}
    for specification in ("conditional", "unconditional"):
        fits["student_" + specification] = student[specification]
        fits["beta_" + specification] = BetaFit(**beta[specification])
    fits["student_calibrated"] = FullnessFit(**calibrated["training"]["parameters_post"])
    return fits


def _cell_probabilities(fit, share, base, edges):
    """Probabilità delle celle di gas tramite CDF, comprese le masse a zero e uno."""
    if isinstance(fit, BetaFit):
        alpha, beta = fit.shapes(share[:, None], base)
        cdf = betainc(alpha, beta, edges)
    elif isinstance(fit, FullnessFit):
        loc = (
            fit.intercept
            + fit.fullness_slope * _logit_share(share)
            + fit.base_slope * np.log(base / 1e9)
        )
        cdf = stdtr(fit.df, (logit(edges) - loc[:, None]) / fit.scale)
    else:
        raise TypeError("Legge di fullness sconosciuta")
    cdf = fit.p_empty + (1 - fit.p_empty - fit.p_full) * cdf
    return np.diff(cdf, axis=1, prepend=0.0, append=1.0)


def _bracket(axis, values):
    """Interpolazione lineare; il bordo serve soltanto nell'alone esterno della griglia."""
    lower = np.clip(np.searchsorted(axis, values, side="right") - 1, 0, len(axis) - 2)
    weight = np.clip((values - axis[lower]) / (axis[lower + 1] - axis[lower]), 0, 1)
    return lower, weight


def _checked_fee(base, gas, limit):
    """Usa la ricorrenza originale; evita overflow int64 anche sui bordi numerici."""
    if int(np.max(base)) * (int(np.max(limit)) // 2 + 1) <= np.iinfo(np.int64).max:
        return _next_fee(base, gas, limit)
    result = _next_fee(np.asarray(base, dtype=object), gas, limit)
    return np.asarray(result, dtype=np.int64)


@dataclass
class StoppingGrid:
    log_base: np.ndarray
    share: np.ndarray
    # Ordine dei gruppi: costi fissi j=2..5, continuazione Bellman k=2..5,
    # continuazione del rolling k=2..5, fullness nei quattro blocchi successivi.
    surfaces: np.ndarray

    def predict(self, parent):
        """Le colonne usate sono esclusivamente quelle del parent già chiuso."""
        base, gas, limit = (
            parent[c].to_numpy() for c in ("base_fee_per_gas", "gas_used", "gas_limit")
        )
        if any(a.dtype.kind not in "iu" for a in (base, gas, limit)) or not len(base):
            raise ValueError("Occorre almeno un parent con dati di blocco interi")
        base, gas, limit = (a.astype(np.int64, copy=False) for a in (base, gas, limit))
        if np.any((base <= 0) | (gas < 0) | (limit < 2) | (gas > limit)):
            raise ValueError("Parent non valido")
        log_price = np.log(base)
        # Anche dopo quattro transizioni e le relative interpolazioni non si
        # devono utilizzare le condizioni artificiali ai margini della griglia.
        margin = 4 * (0.14 + np.max(np.diff(self.log_base)))
        if np.any(
            (log_price < self.log_base[0] + margin) | (log_price > self.log_base[-1] - margin)
        ):
            raise ValueError("Parent fuori dalla griglia protetta; estendere sullo sviluppo")
        i, u = _bracket(self.log_base, log_price)
        j, v = _bracket(self.share, gas / limit)
        immediate = _checked_fee(base, gas, limit)
        # Valutazione per piccoli lotti per contenere la memoria delle 16 superfici.
        result = np.empty((len(parent), 16))
        for start in range(0, len(parent), 16384):
            sl = slice(start, start + 16384)
            ii, jj, uu, vv = i[sl], j[sl], u[sl, None], v[sl, None]
            low = (1 - vv) * self.surfaces[ii, jj] + vv * self.surfaces[ii, jj + 1]
            high = (1 - vv) * self.surfaces[ii + 1, jj] + vv * self.surfaces[ii + 1, jj + 1]
            result[sl] = (1 - uu) * low + uu * high
        committed = np.column_stack((immediate, immediate[:, None] * result[:, :4]))
        rolling = immediate.copy().astype(float)
        for k in range(2, 6):
            wait = committed[:, :k].argmin(axis=1) == k - 1
            rolling = np.where(wait, immediate * result[:, k + 6], rolling)
        return {
            "immediate_wei": immediate,
            "committed_wei": committed,
            "wait_wei": immediate[:, None] * result[:, 4:8],
            "rolling_wei": rolling,
            "fullness": result[:, 12:16],
        }


def solve_grid(fit, training_base_wei, resolution=128, *, gas_limit=60_000_000):
    """Approssimazione di Markov con celle di fullness e interpolazione in log-prezzo.

    B1 è noto esattamente. Le superfici di costo sono espresse come rapporti a B1.
    Il gas limit rappresentativo nella griglia è verificabile contro l'albero
    indipendente che conserva il limit effettivo di ciascun parent.
    """
    base = np.asarray(training_base_wei)
    if base.ndim != 1 or not base.size or np.any(base < 1) or resolution < 16 or gas_limit < 2:
        raise ValueError("Base fee di training, risoluzione o gas limit non validi")
    # Si fissano l'intervallo e l'alone dai soli prezzi di training. Nodi aggiuntivi
    # verso 0 e 1 risolvono il logit e distinguono i blocchi pieni da quelli quasi pieni.
    log_base = np.linspace(np.log(base.min()) - 2.5, np.log(base.max()) + 2.5, resolution // 2 + 1)
    base_nodes = np.maximum(1, np.rint(np.exp(log_base))).astype(np.int64)
    tail = np.geomspace(1, gas_limit / 2, resolution // 4)
    gas = np.unique(
        np.rint(np.r_[np.linspace(0, gas_limit, resolution + 1), tail, gas_limit - tail])
    ).astype(np.int64)
    share = gas / gas_limit
    edges = ((gas[1:] + gas[:-1]) // 2 + 0.5) / gas_limit
    probabilities = np.empty((len(base_nodes), len(gas), len(gas)))
    for i, b in enumerate(base_nodes):
        probabilities[i] = _cell_probabilities(fit, share, b, edges)
    if probabilities.min() < -1e-12 or not np.allclose(
        probabilities.sum(axis=2), 1.0, atol=1e-13, rtol=0
    ):
        raise ArithmeticError("Probabilità delle celle non valide")
    next_base = _checked_fee(base_nodes[:, None], gas[None, :], gas_limit)
    lo, blend = _bracket(log_base, np.log(next_base))
    factor = next_base / base_nodes[:, None]

    # Per ogni futuro stato (B', X') si interpola la superficie in B' e si
    # integra in X' con la legge dello stato attuale, prima della decisione.
    def expectation(values):
        answer = np.empty_like(values)
        for i in range(len(base_nodes)):
            weight = blend[i, :, None]
            child = (1 - weight) * values[lo[i]] + weight * values[lo[i] + 1]
            answer[i] = np.einsum("ab,ab->a", probabilities[i], child)
        return answer

    ones = np.ones_like(factor)
    committed, bellman, rolling = ones, ones, ones
    minimum_committed = ones.copy()
    fullness = np.broadcast_to(2 * share, factor.shape)
    surfaces = np.empty((*ones.shape, 16))
    for step in range(4):
        committed = expectation(factor * committed)
        wait_bellman = expectation(factor * bellman)
        wait_rolling = expectation(factor * rolling)
        fullness = expectation(fullness)
        surfaces[:, :, [step, 4 + step, 8 + step, 12 + step]] = np.stack(
            [committed, wait_bellman, wait_rolling, fullness], axis=-1
        )
        bellman = np.minimum(1, wait_bellman)
        # Le parità danno il primo offset. Una proposta non terminale fa
        # eseguire il livello inferiore sul medesimo parent (Algoritmo 1).
        rolling = np.where(committed < minimum_committed, wait_rolling, rolling)
        minimum_committed = np.minimum(committed, minimum_committed)
    return StoppingGrid(log_base, share, surfaces)


def replay_predictions(pred, origins):
    """Azioni causali e rispettivi costi ex ante in wei/gas allo stato iniziale."""
    starts = np.asarray(origins)
    immediate, committed, wait = (
        pred[key] for key in ("immediate_wei", "committed_wei", "wait_wei")
    )
    if (
        starts.ndim != 1
        or starts.dtype.kind not in "iu"
        or not len(starts)
        or starts.min() < 0
        or int(starts.max()) + 4 >= len(immediate)
    ):
        raise ValueError("Predizioni insufficienti per coprire la scadenza fissa")
    choices = {k: 1 + committed[:, :k].argmin(axis=1) for k in range(2, 6)}
    one_shot = choices[5][starts]
    head = starts.astype(np.int64, copy=True)
    active = np.ones(len(starts), dtype=bool)
    for k in (5, 4, 3, 2):
        active &= wait[head, k - 2] < immediate[head]
        head += active
    return {
        "one_shot": (one_shot, committed[starts, one_shot - 1]),
        "rolling": (rolling_offsets(choices, starts), pred["rolling_wei"][starts]),
        "bellman": (head - starts + 1, np.minimum(immediate[starts], wait[starts, 3])),
    }


def tree_wait_ratio(fit, base, gas, limit, k=5, nodes=16):
    """Quadratura indipendente, con stato e fee interi senza griglia, per pochi parent."""
    if not 2 <= k <= 5 or nodes < 2 or not (base >= 1 and limit >= 2 and 0 <= gas <= limit):
        raise ValueError("Parent, orizzonte o numero di nodi non valido")
    points, weights = np.polynomial.legendre.leggauss(nodes)
    p = (points + 1) / 2
    atoms = [(0.0, fit.p_empty), (1.0, fit.p_full)]
    positive = [(share, mass) for share, mass in atoms if mass > 0]
    weights = np.r_[weights * ((1 - fit.p_empty - fit.p_full) / 2), [mass for _, mass in positive]]

    def recurse(parent_base, used, left):
        immediate = _checked_fee(parent_base, used, limit)
        if left == 1:
            return immediate
        share = used / limit
        if isinstance(fit, BetaFit):
            a, b = fit.shapes(share, parent_base)
            child_share = betaincinv(a[..., None], b[..., None], p)
        else:
            loc = (
                fit.intercept
                + fit.fullness_slope * _logit_share(share)
                + fit.base_slope * np.log(parent_base / 1e9)
            )
            child_share = expit(loc[..., None] + fit.scale * stdtrit(fit.df, p))
        child_share = np.concatenate(
            [child_share] + [np.full((*share.shape, 1), atom) for atom, _ in positive], axis=-1
        )
        child_gas = np.rint(limit * child_share).astype(np.int64)
        child_base = np.broadcast_to(immediate[..., None], child_gas.shape)
        wait = recurse(child_base, child_gas, left - 1) @ weights
        return wait if left == k else np.minimum(immediate, wait)

    return float(recurse(np.asarray(base), np.asarray(gas), k) / _checked_fee(base, gas, limit))


def validation_tree_audit(root):
    """Verifica indipendente su parent di validation scelti senza guardare gli esiti."""
    from .paper_timing_cohort import load_paper_blocks, paper_origins

    blocks = load_paper_blocks(root)
    train = paper_origins(blocks, "training")
    rows = paper_origins(blocks, "validation")
    valid = blocks.iloc[rows]
    # Copre anche gli stati vicini ai limiti del supporto e gas limit dispari.
    positions = np.linspace(0, len(valid) - 1, 8, dtype=int)
    indices = list(positions) + [
        np.argmin(valid.gas_limit),
        np.argmax(valid.gas_limit),
        np.argmin(valid.base_fee_per_gas),
        np.argmax(valid.base_fee_per_gas),
        np.argmin(valid.gas_used / valid.gas_limit),
        np.argmax(valid.gas_used / valid.gas_limit),
    ]
    odd = np.flatnonzero(valid.gas_limit.to_numpy() % 2)
    if len(odd):
        indices.append(odd[0])
    parent = valid.iloc[np.unique(indices)]
    records = []
    for law, fit in archived_fits(root).items():
        forecast = solve_grid(fit, blocks.base_fee_per_gas.to_numpy()[train]).predict(parent)
        ratios = forecast["wait_wei"][:, 3] / forecast["immediate_wei"]
        for row, ratio in zip(parent.itertuples(), ratios, strict=True):
            state = (int(row.base_fee_per_gas), int(row.gas_used), int(row.gas_limit))
            records.append(
                {
                    "law": law,
                    "parent_height": row.block_number,
                    "gas_limit": row.gas_limit,
                    "parent_base_wei": state[0],
                    "parent_fullness": 2 * state[1] / state[2],
                    "grid_128": ratio,
                    "tree_nodes12": tree_wait_ratio(fit, *state, nodes=12),
                    "tree_nodes24": tree_wait_ratio(fit, *state, nodes=24),
                }
            )
    out = root / "outputs/control_exp/paper_stopping"
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(records).to_csv(out / "ar_tree_validation.csv", index=False)


if __name__ == "__main__":
    from pathlib import Path

    validation_tree_audit(Path(__file__).resolve().parents[3])
