"""Validation forecast calibration and empirical joint-cell coverage for each ablation."""

import json
import time

import numpy as np
import pandas as pd
import torch

from ..paper_ml_features import future_fullness
from ..paper_timing_cohort import paper_origins
from . import research_kernel, research_study
from .capacity import peak_rss_bytes
from .combination import immediate
from .research_data import RESULTS, cached_features, development_blocks
from .sequential import diagnostics, states

DEST = RESULTS / "kernel_diagnostics"


def _coverage(p, train, val):
    """Count validation mass landing in a joint cell with no hard-assigned training event."""

    def events(data):
        source, mark, successor, right = data
        idx = np.ravel_multi_index((source, mark, successor), p.shape)
        if right is None:
            return [(idx, np.ones(len(idx)))]
        return [(idx, 1 - right), (idx + p.shape[-1], right)]

    occupied = np.zeros(p.size, dtype=bool)
    for key, weight in events(train):
        occupied[key[weight > 0]] = True
    unseen, zero, prob_observed = np.zeros((3, len(val[0])))
    for key, weight in events(val):
        prob = p.ravel()[key]
        unseen += weight * ~occupied[key]
        zero += weight * (prob == 0)
        prob_observed += weight * prob
    # Expected multiclass Brier under the same barycentric mark assignment as training.
    brier = 1 + np.einsum("imj,imj->i", p, p)[val[0]] - 2 * prob_observed
    return dict(
        n=len(unseen),
        raw_unseen_mass=unseen.mean(),
        kernel_zero_mass=zero.mean(),
        brier_joint=brier.mean(),
        assigned_probability=prob_observed.mean(),
        hard_train_cells=int(occupied.sum()),
        all_joint_cells=p.size,
    )


def _gas(blocks, rows):
    return tuple(blocks[c].to_numpy()[rows + 1] for c in ("gas_used", "gas_limit"))


def coverage(blocks, train, rows, tx, vx, model):
    prices = [immediate(blocks, r) for r in (train, rows)]
    gas = [_gas(blocks, r) for r in (train, rows)]
    common = "edges" in model
    if common:
        bands = [np.searchsorted(model["edges"], price, side="right") for price in prices]
        kernels = model["prob"]
    else:
        bands = [np.searchsorted(model["price_cuts"], price) for price in prices]
        kernels = model["kernels"]
    summary = []
    for group, k in enumerate(kernels):
        indices = [np.flatnonzero(b == group) for b in bands]
        if not len(indices[1]):
            continue
        if common:
            p = k
        else:
            p = k["prob"]
            header = research_kernel._headers(*(v[indices[0]] for v in gas[0]), model["spec"])
            np.testing.assert_array_equal(header["used"], k["used"])
            np.testing.assert_array_equal(header["limit"], k["limit"])
        cohorts = []
        for x, idx, (g, lim) in zip((tx, vx), indices, gas, strict=True):
            if common:
                source = states(x[idx], model["cuts1"], model["cuts2"])
                child = states(x[idx + 1], model["cuts1"], model["cuts2"])
                mark = np.minimum((16 * (g[idx] / lim[idx])).astype(int), 15)
                right = None
            else:
                source = research_kernel.encode(x[idx], k["partition"])
                child = research_kernel.encode(x[idx + 1], k["partition"])
                mark, right, _ = research_kernel._marks(g[idx], lim[idx], header)
            cohorts.append((source, mark, child, right))
        summary.append(dict(price_group=group, **_coverage(p, *cohorts)))
    return pd.DataFrame(summary)


def _common_forecasts(blocks, rows, x, model):
    # The fixed and refreshed members have exactly the same origin one-step distribution.
    # Report that common horizon only; fixed-band powers cannot forecast the refreshed model.
    state = states(x[: len(rows)], model["cuts1"], model["cuts2"])
    band = np.searchsorted(model["edges"], immediate(blocks, rows), side="right")
    actual = future_fullness(blocks, rows)
    tables = []
    for b, p in enumerate(model["prob"]):
        idx = np.flatnonzero(band == b)
        if len(idx):
            k = dict(prob=p, used=model["used"], limit=model["limit"])
            table, _ = diagnostics(k, state[idx], actual[idx])
            tables.append(table.iloc[:1].assign(price_group=b, n=len(idx)))
    return pd.concat(tables, ignore_index=True), pd.DataFrame()


def main():
    torch.set_num_threads(2)
    started = time.monotonic()
    blocks = development_blocks()
    train, rows = [paper_origins(blocks, r) for r in ("training", "validation")]
    roster = research_study.first_stage()
    stage = research_study.read("kernel_stage.json")
    for name in stage["sequence"]:
        record = research_study.read("validation/" + name + ".json")
        roster[name] = {"spec": record["spec"]}
    for encoder in research_study.read("preregistration_details.json")["learning"]:
        roster[stage["winner"] + "__" + encoder] = dict(spec=stage["spec"], encoder=encoder)
    DEST.mkdir(parents=True, exist_ok=True)
    forecasts, dependencies, supports = [], [], []
    for name, cfg in roster.items():
        encoder = cfg.get("encoder", "original")
        tx, vx = [cached_features(blocks, role, encoder) for role in ("training", "validation")]
        model = research_study.fit(blocks, train, tx, cfg["spec"])
        if "edges" in model:
            f, d = _common_forecasts(blocks, rows, vx, model)
        else:
            f, d = research_kernel.forecast_model(blocks, rows, vx, model)
        forecasts.append(f.assign(name=name))
        if len(d):
            dependencies.append(d.assign(name=name))
        supports.append(coverage(blocks, train, rows, tx, vx, model).assign(name=name))
        print(name, flush=True)
    for key, tables in [
        ("marginal", forecasts),
        ("dependence", dependencies),
        ("coverage", supports),
    ]:
        pd.concat(tables, ignore_index=True).to_csv(DEST / (key + "_validation.csv"), index=False)
    info = dict(
        candidates=len(roster),
        seconds=time.monotonic() - started,
        peak_rss_bytes=peak_rss_bytes(),
        support=(
            "Observed source, next gas mark and observed next state. For endpoint pairs "
            "weight each event by the trained interpolation rule. raw_unseen_mass counts "
            "hard-assigned in-band training events; kernel_zero_mass measures residual zero "
            "probability after any sharing. Multiclass Brier scores have different outcome "
            "alphabets across partitions."
        ),
        horizons=(
            "H1–H4 by candidate-specific origin price band, except the matched refreshed/"
            "fixed price comparison with its identical H1 law."
        ),
        selection="Descriptive; never used to rank candidates.",
    )
    (DEST / "resources.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
