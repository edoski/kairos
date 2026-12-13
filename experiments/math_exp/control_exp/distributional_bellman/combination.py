"""Combine the validation-selected prototype and forecast-state resolutions."""

import pickle
import time

import numpy as np
import pandas as pd
import torch

from ..paper_ml_features import future_fullness
from ..paper_timing_cohort import load_paper_blocks, paper_origins
from .capacity import OUTPUT, ROOT, donor_labels, fit_path, load_fit, peak_rss_bytes
from .sequential import diagnostics, fit_kernel, replay, signals, states
from .tree import next_price


def immediate(blocks, rows):
    return next_price(
        *(blocks[c].to_numpy()[rows] for c in ("base_fee_per_gas", "gas_used", "gas_limit"))
    )


def run(blocks, rows, x, model):
    bands = np.searchsorted(model["price_cuts"], immediate(blocks, rows))
    pieces = []
    for j, kernel in enumerate(model["kernels"]):
        # The price regime is observed at the origin and stays fixed along its paths.
        frame, _ = replay(blocks, rows, x, kernel)
        pieces.append(frame.iloc[np.flatnonzero(bands == j)])
    return pd.concat(pieces).sort_index()


def load_encoder(model):
    with (ROOT / model["fit"]).open("rb") as stream:
        fit = pickle.load(stream)
    fit["library"] = dict(means=model["means"])
    return fit


def forecast(blocks, rows, x, model):
    bands = np.searchsorted(model["price_cuts"], immediate(blocks, rows))
    actual = future_fullness(blocks, rows)
    tables, cov = [], []
    for band, kernel in enumerate(model["kernels"]):
        chosen = bands == band
        if not chosen.any():
            continue
        state = states(x[: len(rows)][chosen], kernel["cuts1"], kernel["cuts2"])
        table, lag = diagnostics(kernel, state, actual[chosen])
        tables.append(table.assign(price_group=band, n=chosen.sum()))
        cov.append(lag.assign(price_group=band, n=chosen.sum()))
    return pd.concat(tables), pd.concat(cov)


def validation():
    torch.set_num_threads(2)
    blocks = load_paper_blocks(ROOT)
    train, val = [paper_origins(blocks, r) for r in ("training", "validation")]
    fees = immediate(blocks, train)
    y = future_fullness(blocks, train)
    econ = pd.read_csv(OUTPUT / "economic/validation_scores_k32_b8.csv")
    winner = econ.sort_values(["cost_wei", "name"]).iloc[0]["name"]
    spec = [
        (64, fit_path(64)),
        (32, fit_path(32) if winner == "original" else OUTPUT / f"economic/k32_{winner}.pkl"),
    ]
    for k, path in spec:
        started = time.monotonic()
        with path.open("rb") as stream:
            fit = pickle.load(stream)
        labels = donor_labels(blocks, load_fit(k))
        means = np.stack([y[labels == j].mean(axis=0) for j in range(k)])
        fit["library"] = dict(means=means)
        tx = signals(blocks, np.arange(train[0], train[-1] + 2), fit)
        vx = signals(blocks, np.arange(val[0], val[-1] + 4), fit)
        elapsed = time.monotonic() - started
        for split_price in [False, True] if k == 64 else [False]:
            name = f"combination_{k}" + ("_price" if split_price else "")
            cuts = np.quantile(fees, [0.25, 0.5, 0.75]) if split_price else []
            bands = np.searchsorted(cuts, fees)
            kernels = []
            started = time.monotonic()
            for band in range(len(cuts) + 1):
                kernels.append(fit_kernel(blocks, train, tx, 32, 4, mask=bands == band))
            model = dict(
                fit=str(path.relative_to(ROOT)), means=means, kernels=kernels, price_cuts=cuts
            )
            with (OUTPUT / f"{name}.pkl").open("wb") as stream:
                pickle.dump(model, stream, protocol=5)
            fit_seconds = time.monotonic() - started
            started = time.monotonic()
            result = run(blocks, val, vx, model)
            result.to_parquet(OUTPUT / f"{name}_validation.parquet", index=False)
            seconds = time.monotonic() - started
            table, dep = forecast(blocks, val, vx, model)
            table.to_csv(OUTPUT / f"{name}_forecast.csv", index=False)
            dep.to_csv(OUTPUT / f"{name}_dependence.csv", index=False)
            pd.DataFrame(
                [
                    dict(
                        name=name,
                        shared_signal_seconds=elapsed,
                        fit_seconds=fit_seconds,
                        replay_seconds=seconds,
                        max_rss_bytes=peak_rss_bytes(),
                    )
                ]
            ).to_csv(OUTPUT / f"{name}_resources.csv", index=False)


if __name__ == "__main__":
    validation()
