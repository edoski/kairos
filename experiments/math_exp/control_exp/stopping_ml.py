"""Timing a cinque blocchi sotto la legge a prototipi fissata all'origine.

Il nodo contiene le classi di fullness dei soli blocchi già chiusi dall'origine.
Con R_j=B_{h+1+j}/B_{h+1}, A_j(n)=E[1_n R_j] e P(n)=P(prefisso n),
il prezzo relativo proiettato al nodo di profondità d è r(n)=A_d(n)/P(n).
La transizione dà al figlio c probabilità P(c)/P(n) e prezzo b*r(c)/r(n),
partendo dalla base fee b già nota al parent corrente. Le decisioni sono
omogenee in b. Le masse di costo dei figli si sommano esattamente nella
ricorsione. I prezzi originali dei donatori includono gli arrotondamenti EIP;
i moltiplicatori proiettati sono reali. Lo scoring usa le fee on-chain in wei.
"""

import argparse
import json
import pickle

import numpy as np
import pandas as pd
import torch

from .paper_ml_features import future_fullness
from .paper_ml_paths import decode, fee_paths
from .paper_ml_prototypes import CFG, inputs
from .paper_timing_cohort import load_paper_blocks, paper_origins
from .paper_timing_metrics import rolling_offsets
from .paper_timing_ml import OUT, ROOT, digest
from .paper_timing_policy import _next_fee
from .stopping_metrics import _draw_counts


def fullness_bin(fullness, bins):
    x = np.asarray(fullness)
    if bins < 2 or not np.all((0 <= x) & (x <= 2)):
        raise ValueError("Occorrono almeno due intervalli e fullness in [0,2]")
    return np.minimum(np.floor(x * (bins / 2)).astype(np.int32), bins - 1)


def prefix_costs(fullness, relative, labels, bins):
    """E[1_n R_j | prototipo] su donatori di training, per j=d,...,4."""
    counts = np.bincount(labels)
    if (
        relative.shape != (len(labels), 5)
        or fullness.shape != (len(labels), 4)
        or not np.all(relative > 0)
        or not np.all(relative[:, 0] == 1)
        or np.any(counts == 0)
    ):
        raise ValueError("Biblioteca di traiettorie non valida")
    code = np.zeros(len(labels), dtype=np.int32)
    bins_seen = fullness_bin(fullness, bins)
    costs = []
    for depth in range(4):
        nodes = bins**depth
        group = labels * nodes + code
        columns = [
            np.bincount(group, weights=relative[:, j], minlength=len(counts) * nodes)
            for j in range(depth, 5)
        ]
        amounts = np.stack(columns, axis=1).reshape(len(counts), nodes, 5 - depth)
        costs.append(amounts / counts[:, None, None])
        code = code * bins + bins_seen[:, depth]
    return costs


def plans(probabilities, costs, bins):
    """Induzione su tutti i prefissi possibili prima di leggere la storia realizzata."""
    p = probabilities
    n = len(p)
    amounts = [(p @ level.reshape(len(level), -1)).reshape(n, *level.shape[1:]) for level in costs]
    # Un valore è sempre espresso in unità di probabilità del prefisso × prezzo relativo.
    # A profondità 3 rimangono due prezzi: il valore di attesa è il secondo.
    stop = {}
    bellman_value = None
    for d in reversed(range(4)):
        enter = amounts[d][:, :, 0]
        wait = (
            amounts[d][:, :, 1] if d == 3 else bellman_value.reshape(n, bins**d, bins).sum(axis=2)
        )
        # La stessa somma in un diverso ordine può spostare una parità di pochi ulp.
        stop[d] = enter <= wait + 16 * np.finfo(float).eps * np.maximum(enter, wait)
        bellman_value = np.where(stop[d], enter, wait)

    advance = {}
    rolling_value = [a[:, :, 0] for a in amounts]
    for k in range(2, 6):
        previous = rolling_value
        rolling_value = []
        for d in range(6 - k):
            choices = amounts[d][:, :, :k].argmin(axis=2)
            advance[d, k] = choices == k - 1
            if k == 2:
                move_value = amounts[d][:, :, 1]
            else:
                move_value = previous[d + 1].reshape(n, bins**d, bins).sum(axis=2)
            roll = np.where(advance[d, k], move_value, previous[d])
            rolling_value.append(roll)
    root = amounts[0][:, 0, :]
    first = root.argmin(axis=1)
    expected = dict(
        one_shot=root[np.arange(n), first],
        rolling=rolling_value[0][:, 0],
        bellman=bellman_value[:, 0],
    )
    for key in ("one_shot", "rolling"):
        if np.any(expected["bellman"] > expected[key] + 1e-12):
            raise ArithmeticError(
                "Il valore sotto la legge supera il costo di una policy ammissibile"
            )
    return first + 1, stop, advance, expected, [level[:, :, 0] > 0 for level in amounts]


def play(plan, n, bins, observe):
    """observe(idx, d) rivela solo la fullness del nuovo parent chiuso al passo d."""
    first, stop, advance, _, support = plan
    # Il prior unconditional produce un solo piano per tutte le origini.
    ix = np.zeros(n, dtype=int) if len(first) == 1 else np.arange(n)
    actions = {"one_shot": first[ix]}
    for policy in ("bellman", "rolling"):
        depth = np.zeros(n, dtype=np.int8)
        code = np.zeros(n, dtype=np.int32)
        live = np.ones(n, dtype=bool)
        for k in (5, 4, 3, 2):
            move = np.zeros(n, dtype=bool)
            for d in range(6 - k) if policy == "rolling" else [5 - k]:
                idx = np.flatnonzero(live & (depth == d))
                if not support[d][ix[idx], code[idx]].all():
                    raise ValueError("Prefisso osservato privo di donatori sotto la legge")
                if policy == "bellman":
                    move[idx] = ~stop[d][ix[idx], code[idx]]
                else:
                    move[idx] = advance[d, k][ix[idx], code[idx]]
            if policy == "bellman":
                live = move
            # Dopo K=2 basta l'offset di esecuzione. Nessuna osservazione ulteriore.
            if k > 2:
                for d in np.unique(depth[move]):
                    idx = np.flatnonzero(move & (depth == d))
                    code[idx] = code[idx] * bins + observe(idx, int(d) + 1)
            depth += move
        actions[policy] = depth + 1
    return actions


def probabilities(blocks, rows, fit):
    with torch.inference_mode():
        x = torch.from_numpy(inputs(blocks, rows))
        x.sub_(fit["loc"]).div_(fit["scale"]).clamp_(-CFG["clip_sd"], CFG["clip_sd"])
        return torch.cat(
            [fit["model"](v)[:, : CFG["clusters"]].softmax(1) for v in x.split(8192)]
        ).numpy()


def evaluate(blocks, rows, p, costs, bins):
    base, used, limit = (
        blocks[c].to_numpy() for c in ("base_fee_per_gas", "gas_used", "gas_limit")
    )
    known = _next_fee(base[rows], used[rows], limit[rows])
    all_values = []
    fixed = plans(p, costs, bins) if len(p) == 1 else None
    batch = max(32, min(2048, 131072 // bins**3))
    for j in range(0, len(rows), batch):
        sl = slice(j, j + batch)
        heads = rows[sl]
        plan = fixed or plans(p[sl], costs, bins)

        def observe(idx, depth, heads=heads):
            current = heads[idx] + depth
            return fullness_bin(2.0 * (used[current] / limit[current]), bins)

        offsets = play(plan, len(heads), bins, observe)
        result = {}
        for rule, actions in offsets.items():
            result[f"{rule}__offset"] = actions.astype("int8")
            result[f"{rule}__expected_wei"] = known[sl] * plan[3][rule]
        all_values.append(pd.DataFrame(result))
    return pd.concat(all_values, ignore_index=True)


def donor_trees(blocks, fit, resolutions):
    train = paper_origins(blocks, "training")
    assert train[-1] + 5 < paper_origins(blocks, "validation")[0] - 19
    y = future_fullness(blocks, train)
    # L'addestramento di MiniBatchKMeans lavorava in float32; il termine ||x||² è comune.
    centers = fit["centers"]
    center_norm = np.sum(centers * centers, axis=1)
    labels = np.concatenate(
        [
            (center_norm - 2 * (y[j : j + 4096].astype("f4") @ centers.T)).argmin(axis=1)
            for j in range(0, len(y), 4096)
        ]
    )
    counts = json.loads((OUT / "prototype_fit.json").read_text())["counts"]
    np.testing.assert_array_equal(np.bincount(labels), counts)
    fees = fee_paths(blocks, train)
    relative = fees / fees[:, [0]]
    trees = {b: prefix_costs(y, relative, labels, b) for b in resolutions}
    for t in trees.values():
        np.testing.assert_allclose(t[0][:, 0], fit["library"]["relative"], rtol=1e-12, atol=1e-13)
    return trees


def validation_resolution(blocks, rows, weights, fixed, trees, law):
    """Primo confronto 4/8 su tutta la validation; 16 solo sulla griglia a passo 97."""
    actual = fee_paths(blocks, rows)
    pos = np.arange(0, len(rows), 97)
    days = blocks.timestamp.to_numpy()[rows] // 86400
    _, groups = np.unique(days, return_inverse=True)
    daily_n = np.bincount(groups)
    primary = fixed["bellman__offset"].to_numpy()
    full, sample, contrasts = [], [], []
    previous, last_offsets = None, None
    for bins, tree in trees.items():
        subset = pos if bins == 16 else np.arange(len(rows))
        frame = (
            fixed
            if bins == 4
            else evaluate(
                blocks, rows[subset], weights[subset] if len(weights) > 1 else weights, tree, bins
            )
        )
        for rule in ("one_shot", "rolling", "bellman"):
            chosen = frame[f"{rule}__offset"].to_numpy()
            selected = actual[subset, chosen - 1]
            value = frame[f"{rule}__expected_wei"].to_numpy()
            if bins <= 8:
                full.append(
                    dict(
                        law=law,
                        bins=bins,
                        policy=rule,
                        n=len(rows),
                        expected_wei=value.mean(),
                        realized_wei=selected.mean(),
                        expected_savings_pct=100 * np.mean(1 - value / actual[:, 0]),
                        realized_savings_pct=100 * np.mean(1 - selected / actual[:, 0]),
                        offset_change_vs_4_pct=100 * np.mean(chosen != fixed[f"{rule}__offset"]),
                    )
                )
            if rule != "bellman":
                continue
            if bins == 8:
                delta = selected - actual[subset, primary - 1]
                for metric, diff in (
                    ("cost_wei", delta),
                    ("savings_pp", -100 * delta / actual[:, 0]),
                ):
                    totals = np.bincount(groups, weights=diff)
                    for unit, span in (("day", 1), ("3day_circular", 3)):
                        counts = _draw_counts(len(daily_n), span, 5000, 2026)
                        interval = np.quantile(
                            (counts @ totals) / (counts @ daily_n), [0.025, 0.975]
                        )
                        contrasts.append(
                            dict(
                                law=law,
                                policy=rule,
                                candidate_bins=8,
                                reference_bins=4,
                                metric=metric,
                                cluster=unit,
                                delta=diff.mean(),
                                lower=interval[0],
                                upper=interval[1],
                                n=len(rows),
                                days=len(daily_n),
                                resamples=5000,
                                seed=2026,
                            )
                        )
            sampled_value = value if bins == 16 else value[pos]
            sampled_choice = chosen if bins == 16 else chosen[pos]
            if previous is not None and np.any(sampled_value > previous + 1e-5):
                raise ArithmeticError("Una partizione più fine aumenta il valore atteso")
            sample.append(
                dict(
                    law=law,
                    bins=bins,
                    n=len(pos),
                    stride=97,
                    change_vs_previous_pct=(
                        np.nan
                        if previous is None
                        else 100 * np.mean(sampled_choice != last_offsets)
                    ),
                    offset_change_vs_4_pct=100 * np.mean(sampled_choice != primary[pos]),
                    expected_savings_pct=100 * np.mean(1 - sampled_value / actual[pos, 0]),
                    realized_savings_pct=100
                    * np.mean(1 - actual[pos, sampled_choice - 1] / actual[pos, 0]),
                )
            )
            previous, last_offsets = sampled_value, sampled_choice
    return sample, full, contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=["all", "validation", "testing"], default="all")
    role_arg = parser.parse_args().role
    out = OUT.parent / "paper_stopping"
    out.mkdir(exist_ok=True)
    metadata = json.loads((OUT / "prototype_fit.json").read_text())
    if digest(OUT / "prototype_fit.pkl") != metadata["fit_sha256"]:
        raise ValueError("Pesi dei prototipi diversi dall'archivio")
    with (OUT / "prototype_fit.pkl").open("rb") as stream:
        fit = pickle.load(stream)
    torch.set_num_threads(2)
    blocks = load_paper_blocks(ROOT)
    trees = donor_trees(blocks, fit, [4] if role_arg == "testing" else [2, 4, 8, 16])
    checks = {"resolution": [], "resolution_full": [], "resolution_paired": []}
    for role in ("validation", "testing") if role_arg == "all" else [role_arg]:
        rows = paper_origins(blocks, role)
        ext = np.arange(rows[0], rows[-1] + 4)
        probs = probabilities(blocks, ext, fit)
        arch = pd.read_parquet(
            OUT
            / (
                "prototype_decisions_validation.parquet"
                if role == "validation"
                else "accuracy_audit_decisions.parquet"
            )
        )
        table = pd.DataFrame({"parent_height": blocks.block_number.to_numpy()[rows]})
        np.testing.assert_array_equal(table.parent_height, arch.parent_height)
        for name, p in (
            ("conditional", probs),
            ("unconditional", fit["library"]["prior"][None, :]),
        ):
            law = "prototype_" + name
            # La rete emette probabilità float32; rimuove il solo errore sul loro totale.
            weights = p[: len(rows)].astype("f8")
            weights /= weights.sum(axis=1, keepdims=True)
            fixed = evaluate(blocks, rows, weights, trees[4], 4)
            for c in fixed:
                table[f"{law}__{c}"] = fixed[c]
            raw = decode(p, fit["library"])
            if len(p) == 1:
                raw = {
                    obj: {k: np.broadcast_to(v, len(ext)) for k, v in actions.items()}
                    for obj, actions in raw.items()
                }
            for obj in ("hit", "fee"):
                roll = rolling_offsets(raw[obj], np.arange(len(rows)))
                one = raw[obj][5][: len(rows)]
                prefix = "prototype" if name == "conditional" else law
                for rule, offsets in (("one_shot", one), ("rolling", roll)):
                    col = f"{prefix}_{obj}_{rule}"
                    if col in arch:
                        np.testing.assert_array_equal(offsets, arch[col])
                    if obj == "fee" and rule == "one_shot":
                        np.testing.assert_array_equal(offsets, fixed["one_shot__offset"])
                    if obj == "fee" and rule == "rolling":
                        table[f"{law}__reissued_rolling__offset"] = offsets
            if role == "validation":
                records = validation_resolution(blocks, rows, weights, fixed, trees, law)
                for dest, vals in zip(checks.values(), records, strict=True):
                    dest.extend(vals)
        table.to_parquet(out / f"ml_{role}.parquet", index=False)
        if role == "validation":
            for kind, records in checks.items():
                pd.DataFrame(records).to_csv(out / f"ml_validation_{kind}.csv", index=False)


if __name__ == "__main__":
    main()
