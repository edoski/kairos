"""Timing Ethereum dal modello di fullness della fase 7.6.4, solo base fee."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.special import expit, logit
from scipy.stats import qmc, t

from experiments.math_exp.control_exp import fullness_lags, paper_timing_metrics
from kairos.temporal import _forming_child_base_fee

SPECIFICATIONS = {"unconditional": (), "base": (1,), "fullness": (0,), "conditional": (0, 1)}
COLUMNS = ["block_number", "gas_used", "gas_limit", "base_fee_per_gas"]
SEED = 42
DRAWS = 512
SENSITIVITY_DRAWS = 4096
SENSITIVITY_STRIDE = 251


def _logit_share(share):
    return logit(np.where(share == 0, 1e-6, np.where(share == 1, 1 - 1e-6, share)))


@dataclass(frozen=True)
class FullnessFit:
    intercept: float
    fullness_slope: float
    base_slope: float
    scale: float
    df: float
    p_empty: float
    p_full: float


def fit_timing_policies(blocks, train):
    """Stima per MLE sui soli target h+1 collegati ai parent del training ufficiale."""
    train = np.asarray(train, dtype=np.int64)
    if (
        not len(train)
        or train[0] < 0
        or train[-1] + 1 >= len(blocks)
        or np.any(np.diff(train) != 1)
    ):
        raise ValueError("Il training richiede parent consecutivi e target h+1 disponibili")
    series = blocks.iloc[train[0] : train[-1] + 2]
    if not series.block_number.diff().iloc[1:].eq(1).all():
        raise ValueError("Training interrotto")
    share = (series.gas_used / series.gas_limit).to_numpy()
    base = series.base_fee_per_gas.to_numpy()[:-1]
    if not np.all((share >= 0) & (share <= 1)) or np.any(base <= 0):
        raise ValueError("Stato di training fuori dal supporto")
    x = np.column_stack([_logit_share(share[:-1]), np.log(base / 1e9)])
    fits = {}
    for name, columns in SPECIFICATIONS.items():
        # La posizione è affine: valori in 0 e nei versori recuperano i coefficienti
        # nelle unità naturali dal fit standardizzato usato nella fase 7.6.5.
        basis = np.vstack([np.zeros(len(columns)), np.eye(len(columns))])
        (locations, scale, df, p0, p2), _ = fullness_lags.student_fit(
            x[:, columns], 2 * share[1:], basis, penalty=0
        )
        slopes = np.zeros(2)
        slopes[list(columns)] = locations[1:] - locations[0]
        fits[name] = FullnessFit(locations[0], *slopes, scale, df, p0, p2)
    return fits


def _next_fee(base, gas, limit):
    """Versione vettoriale della ricorrenza intera, su input già verificati."""
    target = limit // 2
    distance = gas - target
    change = base * np.abs(distance) // target // 8
    return base + np.where(distance > 0, np.maximum(change, 1), -change)


def _paths(parent, fit, shocks):
    """Sceglie K=2..5 con iniziativa unica, usando gli stessi percorsi per i due obiettivi."""
    used, limit, parent_base = (parent[c].to_numpy()[:, None] for c in COLUMNS[1:])
    if (
        np.any(limit < 2)
        or np.any((used < 0) | (used > limit))
        or np.any(parent_base <= 0)
        or int(parent_base.max()) * 2 * (int(limit.max()) // 2 + 1) > np.iinfo(np.int64).max
    ):
        raise ValueError("Gas/base fee incompatibili con la ricorrenza in int64")
    # Si congela il gas limit osservato al parent sugli al più quattro blocchi simulati.
    base = _next_fee(parent_base, used, limit)
    min_fee = np.broadcast_to(base, (len(parent), shocks.shape[0])).copy()
    min_action = np.ones_like(min_fee, dtype=np.uint8)
    means = [base[:, 0]]
    hit, fee = [], []
    for step in range(4):
        location = fit.intercept
        if fit.fullness_slope:
            location = location + fit.fullness_slope * _logit_share(used / limit)
        if fit.base_slope:
            location = location + fit.base_slope * np.log(parent_base / 1e9)
        share = expit(location + shocks[:, step])
        used = np.rint(share * limit).astype(np.int64)
        parent_base, base = base, _next_fee(base, used, limit)
        better = base < min_fee
        min_action = np.where(better, step + 2, min_action)
        min_fee = np.minimum(base, min_fee)
        means.append(base.mean(axis=1))
        votes = np.column_stack([(min_action == a).sum(axis=1) for a in range(1, step + 3)])
        hit.append(1 + votes.argmax(axis=1))
        fee.append(1 + np.column_stack(means).argmin(axis=1))
    return np.column_stack(hit), np.column_stack(fee)


def predict_timing_policy(blocks, origins, name, fit, draws=DRAWS):
    """Offset 1-based; quadratura Sobol congiunta a 4 dimensioni, comune a tutte le origini."""
    if draws < 2 or draws & (draws - 1):
        raise ValueError("Sobol richiede una potenza di due")
    points = qmc.Sobol(d=4, scramble=True, seed=SEED).random_base2(draws.bit_length() - 1)
    interior = np.clip((points - fit.p_empty) / (1 - fit.p_empty - fit.p_full), 0, 1)
    shocks = fit.scale * t.ppf(interior, fit.df)
    origins = np.asarray(origins, dtype=np.int64)
    if (
        not len(origins)
        or origins[0] < 0
        or origins[-1] >= len(blocks)
        or np.any(np.diff(origins) <= 0)
    ):
        raise ValueError("Origini di previsione non valide")
    chosen = blocks.iloc[origins][COLUMNS]
    batch = max(1, 131072 // draws)
    actions = [[], []]
    for start in range(0, len(chosen), batch):
        for output, selection in zip(
            actions, _paths(chosen.iloc[start : start + batch], fit, shocks), strict=True
        ):
            output.append(selection.astype("uint8"))
    tables = []
    for objective, values in zip(("hit", "fee"), actions, strict=True):
        table = pd.DataFrame(np.vstack(values), columns=["k2", "k3", "k4", "k5"])
        tables.append(
            table.assign(
                parent_height=chosen.block_number.to_numpy(),
                specification=name,
                objective=objective,
            )
        )
    return pd.concat(tables, ignore_index=True)


def _digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def run_timing_policy(blocks, train, origins, output_dir):
    """Calcola o riusa risultati certificati; train/origins sono posizioni iloc crescenti."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train, origins = np.asarray(train, dtype=np.int64), np.asarray(origins, dtype=np.int64)
    if (
        len(train) < 3
        or len(origins) < 4
        or train[0] < 0
        or origins[-1] + 2 >= len(blocks)
        or np.any(np.diff(origins) != 1)
        or np.any(np.diff(train) != 1)
        or train[-1] + 1 >= origins[0]
    ):
        raise ValueError("Servono test contiguo e training con esiti anteriori")
    manifest = output_dir / "student_manifest.json"
    files = ("student_actions.parquet", "student_fit.csv", "student_quadrature.csv")
    inputs = {
        "train": blocks.block_number.iloc[train[[0, -1]]].tolist(),
        "n_train": len(train),
        "predict": blocks.block_number.iloc[origins[[0, -1]]].tolist(),
        "n_predict": len(origins),
        "seed": SEED,
        "draws": DRAWS,
        "sensitivity_draws": SENSITIVITY_DRAWS,
        "sensitivity_stride": SENSITIVITY_STRIDE,
        "module_sha256": _digest(__file__),
        "student_fit_module_sha256": _digest(fullness_lags.__file__),
        "metrics_module_sha256": _digest(paper_timing_metrics.__file__),
        "input_sha256": sha256(
            np.ascontiguousarray(blocks[COLUMNS].to_numpy(), dtype="<i8").tobytes()
        ).hexdigest(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
    }
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved.get("inputs") == inputs and all(
            (output_dir / f).is_file()
            and saved.get("output_sha256", {}).get(f) == _digest(output_dir / f)
            for f in files
        ):
            return pd.read_parquet(output_dir / files[0])
    fits = fit_timing_policies(blocks, train)
    tables = [predict_timing_policy(blocks, origins, name, fit) for name, fit in fits.items()]
    actions = pd.concat(tables, ignore_index=True)
    for col in ("specification", "objective"):
        actions[col] = actions[col].astype("category")

    # Controllo indipendente della formula intera sul parent: include il caso gas limit dispari.
    for i in origins[::SENSITIVITY_STRIDE]:
        row = blocks.iloc[i]
        exact = _forming_child_base_fee(
            int(row.base_fee_per_gas), int(row.gas_used), int(row.gas_limit)
        )
        assert exact == int(blocks.base_fee_per_gas.iat[i + 1])

    # Stessi parent iniziali e fino a tre aggiornamenti per ricostruire anche la cascata.
    sample = origins[:-3:SENSITIVITY_STRIDE]
    replay = np.unique((sample[:, None] + np.arange(4)).ravel())

    dense = predict_timing_policy(
        blocks, replay, "conditional", fits["conditional"], SENSITIVITY_DRAWS
    )
    checks = []
    for objective in ("hit", "fee"):
        a = actions[
            (actions.specification == "conditional") & (actions.objective == objective)
        ].set_index("parent_height")
        b = dense[dense.objective == objective].set_index("parent_height")
        fine_rows = blocks.block_number.iloc[replay].to_numpy()
        initial = np.searchsorted(replay, sample)
        decisions = {}
        for label, frame in (("low", a), ("high", b)):
            offsets = {k: frame.loc[fine_rows, f"k{k}"].to_numpy() for k in range(2, 6)}
            decisions[label] = {f"k{k}": offsets[k][initial] for k in offsets}
            decisions[label]["rolling"] = paper_timing_metrics.rolling_offsets(offsets, initial)
        outcomes = blocks.base_fee_per_gas.to_numpy()[sample[:, None] + np.arange(1, 6)]
        for label, low in decisions["low"].items():
            high = decisions["high"][label]
            horizon = 5 if label == "rolling" else int(label[-1])
            truth = 1 + np.argmin(outcomes[:, :horizon], axis=1)
            rows = np.arange(len(truth))
            price_delta = (outcomes[rows, low - 1] - outcomes[rows, high - 1]) / outcomes[:, 0]
            checks.append(
                dict(
                    objective=objective,
                    policy=label,
                    n=len(low),
                    fraction_changed=np.mean(low != high),
                    delta_accuracy_high_minus_low=np.mean(high == truth) - np.mean(low == truth),
                    delta_savings_high_minus_low=price_delta.mean(),
                )
            )
    actions.to_parquet(output_dir / files[0], index=False)
    pd.DataFrame([{"specification": n, **asdict(f)} for n, f in fits.items()]).to_csv(
        output_dir / files[1], index=False
    )
    pd.DataFrame(checks).to_csv(output_dir / files[2], index=False)
    manifest.write_text(
        json.dumps(
            {"inputs": inputs, "output_sha256": {f: _digest(output_dir / f) for f in files}},
            indent=2,
        )
    )
    return actions
