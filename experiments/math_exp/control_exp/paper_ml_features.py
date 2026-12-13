"""Variabili di mercato Ethereum note alla chiusura del parent e target separati."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from experiments.math_exp.control_exp.paper_timing_policy import _next_fee
from kairos.temporal import _forming_child_base_fee

HISTORY = 20
WINDOWS = (4, 12, 20)
LAGGED = ("log_tx_count", "log_tip_p50", "log_tip_p90")
SUMMARY = ("fullness", *LAGGED)
PARENT = (
    "fullness",
    "log_base_gwei",
    "log_child_base_gwei",
    "log_gas_limit",
    "log_tx_count",
    "interval_seconds",
    "log_tip_p50",
    "log_tip_p90",
    "log_tip_spread",
    "empty",
    "log_gas_per_tx",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
)


def feature_names():
    """Ordine delle colonne di features(); lag zero indica il parent appena chiuso."""
    names = list(PARENT)
    names.extend(f"fullness_lag{lag}" for lag in range(1, HISTORY))
    names.extend(f"{name}_lag{lag}" for name in LAGGED for lag in (1, 2, 4, 8))
    for window in WINDOWS:
        names.extend(f"{name}_mean{window}" for name in SUMMARY)
        names.extend(f"fullness_{stat}{window}" for stat in ("std", "min", "max"))
        names.append(f"log_base_change{window}")
    return names


def _positions(blocks, rows, past, ahead):
    rows = np.asarray(rows)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows):
        raise ValueError("Servono posizioni intere di parent in un vettore non vuoto")
    if rows.min() < past or rows.max() >= len(blocks) - ahead:
        raise ValueError("Storia o target fuori dagli estremi del dataset")
    start, stop = int(rows.min()) - past, int(rows.max()) + ahead + 1
    frame = blocks.iloc[start:stop]
    if np.any(np.diff(frame.block_number.to_numpy()) != 1):
        raise ValueError("Blocchi non consecutivi nel periodo richiesto")
    return frame, rows.astype(np.int64, copy=False) - start


def _fullness(frame):
    used, limit = frame.gas_used.to_numpy(), frame.gas_limit.to_numpy()
    if np.any(limit < 2) or np.any((used < 0) | (used > limit)):
        raise ValueError("Gas fuori dal supporto")
    return 2.0 * (used / limit)


def features(blocks, rows):
    """Una riga float32 per parent h. Ogni input usa i soli blocchi h−19,...,h."""
    frame, pos = _positions(blocks, rows, HISTORY - 1, 0)
    full = _fullness(frame)
    used, limit, base, tx, ts, p50, p90 = (
        frame[c].to_numpy()
        for c in (
            "gas_used",
            "gas_limit",
            "base_fee_per_gas",
            "tx_count",
            "timestamp",
            "effective_priority_fee_per_gas_p50",
            "effective_priority_fee_per_gas_p90",
        )
    )
    if np.any(base <= 0) or np.any(tx < 0) or np.any(p50 < 0) or np.any(p90 < p50):
        raise ValueError("Prezzi o numero di transazioni fuori dal supporto")
    if np.any(np.diff(ts) <= 0):
        raise ValueError("Timestamp dei blocchi non strettamente crescenti")
    log_base = np.log(base / 1e9)
    series = dict(
        fullness=full,
        log_tx_count=np.log1p(tx.astype(float)),
        log_tip_p50=np.log1p(p50.astype(float)),
        log_tip_p90=np.log1p(p90.astype(float)),
    )

    # Il prossimo prezzo è determinato dagli interi dell’ultimo header chiuso.
    b, g, lim = base[pos], used[pos], limit[pos]
    if int(b.max()) * int(lim.max()) <= np.iinfo(np.int64).max:
        child = _next_fee(b, g, lim)
    else:
        child = np.fromiter(
            (
                _forming_child_base_fee(int(bb), int(gg), int(ll))
                for bb, gg, ll in zip(b, g, lim, strict=True)
            ),
            dtype=float,
            count=len(pos),
        )

    names = feature_names()
    out = np.empty((len(rows), len(names)), dtype=np.float32)
    indices = {name: i for i, name in enumerate(names)}

    def put(name, values):
        out[:, indices[name]] = values

    for name in SUMMARY:
        put(name, series[name][pos])
    put("log_base_gwei", log_base[pos])
    put("log_child_base_gwei", np.log(child / 1e9))
    put("log_gas_limit", np.log(lim.astype(float)))
    put("interval_seconds", ts[pos] - ts[pos - 1])
    put("log_tip_spread", series["log_tip_p90"][pos] - series["log_tip_p50"][pos])
    put("empty", tx[pos] == 0)
    put("log_gas_per_tx", np.log1p(g / np.maximum(tx[pos], 1)))
    hour = 2 * np.pi * (ts[pos] % 86_400) / 86_400
    weekday = 2 * np.pi * ((ts[pos] // 86_400 + 4) % 7) / 7
    put("hour_sin", np.sin(hour))
    put("hour_cos", np.cos(hour))
    put("weekday_sin", np.sin(weekday))
    put("weekday_cos", np.cos(weekday))

    for lag in range(1, HISTORY):
        put(f"fullness_lag{lag}", full[pos - lag])
    for name in LAGGED:
        for lag in (1, 2, 4, 8):
            put(f"{name}_lag{lag}", series[name][pos - lag])
    for window in WINDOWS:
        end = pos - window + 1
        for name in SUMMARY:
            history = sliding_window_view(series[name], window)
            put(f"{name}_mean{window}", history.mean(axis=1)[end])
        history = sliding_window_view(full, window)
        mean = history.mean(axis=1)[end]
        mean_square = sliding_window_view(full**2, window).mean(axis=1)[end]
        put(f"fullness_std{window}", np.sqrt(np.maximum(mean_square - mean**2, 0)))
        put(f"fullness_min{window}", history.min(axis=1)[end])
        put(f"fullness_max{window}", history.max(axis=1)[end])
        put(f"log_base_change{window}", log_base[pos] - log_base[end])
    if not np.isfinite(out).all():
        raise ValueError("Feature non finite")
    return out


def future_fullness(blocks, rows):
    """Quattro etichette: X[h+1],...,X[h+4], generate solo per addestramento o score."""
    frame, pos = _positions(blocks, rows, 0, 4)
    return _fullness(frame)[pos[:, None] + np.arange(1, 5)]
