"""Legge empirica delle traiettorie future e decodifica delle due regole di timing."""

import numpy as np

GRID = (np.arange(40) + 0.5) / 20


def fee_paths(blocks, rows):
    return blocks.base_fee_per_gas.to_numpy()[rows[:, None] + np.arange(1, 6)]


def path_classes(y, fees):
    if y.shape != (len(fees), 4) or fees.shape[1] != 5 or np.any(fees <= 0):
        raise ValueError("Occorrono quattro fullness e cinque prezzi positivi")
    bits = 1 << np.arange(4)
    records = fees[:, 1:] < np.minimum.accumulate(fees, axis=1)[:, :-1]
    return {"record": (records @ bits).astype("i1"), "sign": ((y < 1) @ bits).astype("i1")}


def summarize_paths(y, fees, classes):
    """Ogni donatore conserva quattro fullness consecutive e cinque prezzi relativi."""
    counts = np.bincount(classes, minlength=16)
    if np.any(counts == 0):
        raise ValueError("Una classe manca dalla biblioteca di training")
    ratio = fees / fees[:, [0]]
    shares = counts / counts.sum()
    means, relative, cdfs = [], [], []
    hits = {k: [] for k in range(2, 6)}
    for c in range(16):
        selected = classes == c
        paths = y[selected]
        prices = ratio[selected]
        means.append(paths.mean(axis=0))
        relative.append(prices.mean(axis=0))
        cdfs.append(np.column_stack([(paths <= t).mean(axis=0) for t in GRID]))
        for k in hits:
            first = fees[selected, :k].argmin(axis=1)
            hits[k].append(np.bincount(first, minlength=k) / len(first))
    return dict(
        prior=shares,
        means=np.array(means),
        relative=np.array(relative),
        cdfs=np.array(cdfs),
        hits={k: np.array(v) for k, v in hits.items()},
    )


def decode(p, library):
    """Integra analiticamente la legge discreta. I pareggi scelgono il primo blocco."""
    expected = p @ library["relative"]
    return {
        "fee": {k: (1 + expected[:, :k].argmin(axis=1)).astype("i1") for k in range(2, 6)},
        "hit": {k: (1 + (p @ v).argmax(axis=1)).astype("i1") for k, v in library["hits"].items()},
    }


def forecast_scores(p, library, realized):
    """CRPS su [0,2] per quadratura ai 40 punti medi. Medie e CDF della stessa legge."""
    error = p @ library["means"] - realized
    scores = []
    for j in range(4):
        total = 0.0
        for start in range(0, len(p), 8192):
            part = slice(start, start + 8192)
            predicted = p[part] @ library["cdfs"][:, j, :]
            total += np.square(predicted - (realized[part, j, None] <= GRID)).sum()
        scores.append(
            dict(
                horizon=j + 1,
                mae=np.abs(error[:, j]).mean(),
                rmse=np.sqrt(np.mean(error[:, j] ** 2)),
                bias=error[:, j].mean(),
                crps_grid=total * (2 / len(GRID)) / len(p),
            )
        )
    return scores
