"""Confronto delle loss sul training pubblico. Il replay usa il Bellman hard comune."""

import argparse
import copy
import json
import pickle
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ..paper_ml_features import future_fullness
from ..paper_ml_paths import fee_paths
from ..paper_ml_prototypes import CFG, inputs
from ..paper_timing_cohort import DATASET_SHA256, PAPER_WINDOWS, load_paper_blocks, paper_origins
from ..paper_timing_ml import ROOT, digest, write_json
from ..stopping_ml import fullness_bin, prefix_costs
from .tree import next_price

OUTPUT = ROOT / "outputs/control_exp/distributional_bellman/economic"
# Temperature in frazioni del prezzo di entrata al nodo.
VARIANTS = {
    "control": (0.0, 0.0),
    "price": (0.0, 0.0),
    "l1_t005": (1.0, 0.005),
    "l4_t005": (4.0, 0.005),
    "l1_t020": (1.0, 0.020),
    "l4_t020": (4.0, 0.020),
}
PROTOCOL = dict(stride=3, epochs=3, lr=0.0003, batch=2048, train_bins=4, seed=2026)


def soft_plan(weights, costs, bins, temperature):
    """Pr(stop|prefisso) per TUTTI i nodi, senza consultare la traiettoria etichettata."""
    if temperature <= 0:
        raise ValueError("La temperatura del surrogato deve essere positiva")
    last = weights @ costs[-1]
    enter, wait = last.chunk(2, dim=1)
    gates = []
    for depth in (3, 2, 1, 0):
        # I valori sono masse di costo. Il rapporto elimina la massa del prefisso.
        gate = torch.sigmoid((wait - enter) / enter.clamp_min(1e-15) / temperature)
        gates.append(gate)
        if depth:
            value = torch.lerp(wait, enter, gate)
            wait = value.reshape(len(weights), -1, bins).sum(dim=2)
            enter = weights @ costs[depth - 1]
    return list(reversed(gates))


def realized_soft_cost(gates, observed_bins, prices, bins):
    """Costo medio dei cinque stop di una policy randomizzata su un percorso realizzato."""
    n = len(prices)
    row = torch.arange(n, device=prices.device)
    prefix = torch.zeros(n, device=prices.device, dtype=torch.long)
    survival = torch.ones_like(prices[:, 0])
    cost = torch.zeros_like(survival)
    for depth, decisions in enumerate(gates):
        stop = decisions[row, prefix]
        cost = cost + survival * stop * prices[:, depth]
        survival = survival * (1 - stop)
        if depth < 3:
            prefix = bins * prefix + observed_bins[:, depth]
    return cost + survival * prices[:, 4]


def soft_library(fullness, fees, labels, bins):
    levels = prefix_costs(fullness, fees / fees[:, [0]], labels, bins)
    prices = [level[:, :, 0] for level in levels[:-1]]
    prices.append(np.concatenate([levels[-1][:, :, j] for j in (0, 1)], axis=1))
    return [torch.from_numpy(np.ascontiguousarray(price, dtype=np.float32)) for price in prices]


def peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def train(blocks, k, variants):
    from .capacity import donor_labels, fit_path, load_fit

    OUTPUT.mkdir(parents=True, exist_ok=True)
    fit = load_fit(k)
    rows = paper_origins(blocks, "training")
    assert rows[-1] + 5 < paper_origins(blocks, "validation")[0] - 19
    labels = donor_labels(blocks, fit)
    y = future_fullness(blocks, rows)
    fees = fee_paths(blocks, rows)
    # La prima opportunità è nota alla chiusura del parent; verifica l'identità in wei.
    known = next_price(
        *(blocks[c].to_numpy()[rows] for c in ("base_fee_per_gas", "gas_used", "gas_limit"))
    )
    np.testing.assert_array_equal(known, fees[:, 0])
    scale_wei = known.mean()
    library = soft_library(y, fees, labels, PROTOCOL["train_bins"])
    sampled = slice(None, None, PROTOCOL["stride"])
    headers = rows[sampled]
    features = torch.empty((len(headers), len(fit["loc"])), dtype=torch.float32)
    for j in range(0, len(headers), 32768):
        sl = slice(j, j + 32768)
        features[sl] = torch.from_numpy(inputs(blocks, headers[sl]))
    features.sub_(fit["loc"]).div_(fit["scale"]).clamp_(-CFG["clip_sd"], CFG["clip_sd"])
    targets = torch.tensor(y[sampled], dtype=torch.float32)
    classes = torch.tensor(labels[sampled], dtype=torch.long)
    prices = torch.tensor(fees[sampled] / scale_wei, dtype=torch.float32)
    prefixes = torch.tensor(fullness_bin(y[sampled], PROTOCOL["train_bins"]), dtype=torch.long)
    strata = np.quantile(known, (0.25, 0.5, 0.75))
    info = dict(
        **PROTOCOL,
        k=k,
        origin_model_sha256=digest(fit_path(k)),
        data_sha256=DATASET_SHA256,
        cohorts=PAPER_WINDOWS,
        origins=len(rows),
        gradient_origins=len(features),
        variants=VARIANTS,
        source_sha256=digest(Path(__file__)),
        training_price_mean_wei=scale_wei,
        training_price_quartiles_wei=strata.tolist(),
        price_weight_effective_n=float(
            known[sampled].astype(float).sum() ** 2 / np.square(known[sampled].astype(float)).sum()
        ),
        torch=torch.__version__,
    )
    write_json(OUTPUT / f"protocol_k{k}.json", info)
    del y, fees, known
    for name in variants:
        lam, temp = VARIANTS[name]
        model = copy.deepcopy(fit["model"]).train()
        opt = torch.optim.AdamW(
            model.parameters(), lr=PROTOCOL["lr"], weight_decay=CFG["weight_decay"]
        )
        gen = torch.Generator().manual_seed(PROTOCOL["seed"])
        started = time.perf_counter()
        history = []
        for epoch in range(PROTOCOL["epochs"]):
            sums = np.zeros(3)
            for index in torch.randperm(len(features), generator=gen).split(PROTOCOL["batch"]):
                logits, aux = model(features[index]).split((k, 4), dim=1)
                ce = F.cross_entropy(logits, classes[index], reduction="none")
                mse = (2 * aux.sigmoid() - targets[index]).square().mean(dim=1)
                probabilistic = ce + CFG["aux_mse_weight"] * mse
                if name == "price":
                    probabilistic = probabilistic * prices[index, 0]
                loss = probabilistic.mean()
                econ = 0.0
                if lam:
                    gates = soft_plan(logits.softmax(dim=1), library, PROTOCOL["train_bins"], temp)
                    path_cost = realized_soft_cost(
                        gates, prefixes[index], prices[index], PROTOCOL["train_bins"]
                    )
                    economic = (path_cost - prices[index, 0]).mean()
                    loss = loss + lam * economic
                    econ = economic.detach().item()
                if not torch.isfinite(loss):
                    raise ArithmeticError("Loss non finita")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sums += len(index) * np.array(
                    [ce.detach().mean().item(), mse.detach().mean().item(), econ]
                )
            history.append((sums / len(features)).tolist())
            print(f"K={k} {name} epoca {epoch + 1}, CE/MSE/econ {history[-1]}", flush=True)
        if not all(torch.isfinite(v).all() for v in model.parameters()):
            raise ArithmeticError("Pesi del modello non finiti")
        dest = OUTPUT / f"k{k}_{name}.pkl"
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            pickle.dump({**fit, "model": model.eval()}, stream, protocol=5)
        tmp.replace(dest)
        write_json(
            dest.with_suffix(".json"),
            dict(
                name=name,
                k=k,
                lambda_econ=lam,
                temperature=temp,
                checkpoint=dest.name,
                fit_sha256=digest(dest),
                history_ce_mse_econ=history,
                protocol_sha256=digest(OUTPUT / f"protocol_k{k}.json"),
                training_seconds=time.perf_counter() - started,
                peak_process_rss_mib=peak_rss_mib(),
            ),
        )


def score(blocks, k, bins, partition, names):
    from .capacity import donor_labels, load_fit, predict
    from .capacity_validation import diagnostics
    from .capacity_validation import scores as summarize
    from .tree import build_tree, evaluate_tree

    base_fit = load_fit(k)
    labels = donor_labels(blocks, base_fit)
    tree = build_tree(blocks, labels, bins=bins, partition=partition)
    rows = paper_origins(blocks, "validation")
    truth, fees = future_fullness(blocks, rows), fee_paths(blocks, rows)
    protocol = json.loads((OUTPUT / f"protocol_k{k}.json").read_text())
    price_quartile = (
        np.digitize(fees[:, 0], protocol["training_price_quartiles_wei"], right=True) + 1
    )
    tags = f"k{k}_b{bins}" + ("" if partition == "uniform" else f"_{partition}")
    donors = future_fullness(blocks, paper_origins(blocks, "training"))
    scores, regimes, forecasts, dependencies = [], [], [], []
    outputs = {"parent_height": blocks.block_number.to_numpy()[rows]}
    for name in names:
        start = time.perf_counter()
        if name == "original":
            fit = base_fit
        else:
            dest = OUTPUT / f"k{k}_{name}.pkl"
            if digest(dest) != json.loads(dest.with_suffix(".json").read_text())["fit_sha256"]:
                raise ValueError("Il checkpoint differisce dal fit")
            with dest.open("rb") as stream:
                fit = pickle.load(stream)
        p = predict(blocks, rows, fit)
        evaluated = evaluate_tree(blocks, rows, p, tree)
        elapsed = time.perf_counter() - start
        off = evaluated["offset"].to_numpy()
        outputs[name] = off
        common = dict(name=name, k=k, bins=bins, partition=partition)
        scores.append(
            dict(
                **common,
                **summarize(fees, evaluated),
                infer_and_hard_replay_seconds=elapsed,
                peak_process_rss_mib=peak_rss_mib(),
                fallback_origins=int((evaluated["fallback_depth"] != 0).sum()),
            )
        )
        for quartile in (1, 2, 3, 4):
            mask = price_quartile == quartile
            regimes.append(
                dict(
                    **common,
                    training_price_quartile=quartile,
                    **summarize(fees[mask], evaluated.loc[mask]),
                )
            )
        forecast, cov = diagnostics(donors, labels, p, truth)
        forecasts.extend(dict(**common, **rec) for rec in forecast.to_dict("records"))
        dependencies.extend(dict(**common, **rec) for rec in cov.to_dict("records"))
        print(f"Validation {tags} {name} {scores[-1]['cost_wei']:.3f} wei/gas", flush=True)
    for title, records in (
        ("scores", scores),
        ("regimes", regimes),
        ("forecasts", forecasts),
        ("dependence", dependencies),
    ):
        pd.DataFrame(records).to_csv(OUTPUT / f"validation_{title}_{tags}.csv", index=False)
    pd.DataFrame(outputs).to_parquet(OUTPUT / f"validation_offsets_{tags}.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score"))
    parser.add_argument("--clusters", type=int, default=32)
    parser.add_argument("--bins", type=int, default=8)
    parser.add_argument("--partition", default="uniform")
    parser.add_argument("--variants", nargs="+", choices=("original", *VARIANTS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    blocks = load_paper_blocks(ROOT)
    if args.stage == "train":
        train(blocks, args.clusters, args.variants or list(VARIANTS))
    else:
        score(
            blocks,
            args.clusters,
            args.bins,
            args.partition,
            args.variants or ["original", *VARIANTS],
        )


if __name__ == "__main__":
    main()
