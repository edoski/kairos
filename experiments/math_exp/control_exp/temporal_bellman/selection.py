"""Prespecified two-fold nomination using only immutable training-fold score files."""

import argparse
import hashlib
import itertools
import json
import math
import os
import tempfile
from pathlib import Path

import pandas as pd

from . import data
from .train import model_name


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def _publish(path, content):
    # Publish a complete file exclusively, including concurrent retries.
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(content)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"Existing immutable selection differs: {path.name}") from None


def _json(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def _roster(reg, extra=()):
    models = [
        (arch, loss, reg["lag"])
        for arch, loss in itertools.product(reg["architectures"], reg["losses"])
    ]
    return [(arch, loss, lag, n1) for arch, loss, lag in [*models, *extra] for n1 in reg["grids"]]


def _rank(directory, reg, roster, allowed_extra=()):
    folds = reg["folds"]
    if tuple(folds) != ("fold1", "fold2"):
        raise ValueError("Selection supports only the two registered training folds")
    names = {
        f"{model_name(arch, loss, lag)}_g{n1}": (arch, loss, lag, n1)
        for arch, loss, lag, n1 in roster
    }
    controls = {f"mlp_g{n1}": ("mlp", None, None, n1) for n1 in reg["grids"]}
    expected = {**names, **controls}
    scores, hashes = {}, {}
    first, last = data.PAPER_WINDOWS["training"]
    endpoints = [int((last + 1 - first) * fraction) for fraction in reg["fractional_ends"]]
    for fold_id, split in enumerate(folds):
        fit_n = endpoints[fold_id]
        eval_first, eval_last = first + fit_n + reg["purge"], first + endpoints[fold_id + 1] - 1
        root = directory / "results" / split
        present = {p.parent.name for p in root.glob("*/score.json")}
        missing = expected.keys() - present
        unknown = present - expected.keys() - set(allowed_extra)
        if missing or unknown:
            raise ValueError(
                f"{split} score roster: missing={sorted(missing)}, unexpected={sorted(unknown)}"
            )
        crps_by_model = {}
        for name, (arch, loss, lag, n1) in expected.items():
            path = root / name / "score.json"
            content = path.read_bytes()
            row = json.loads(content)
            model = "mlp" if arch == "mlp" else model_name(arch, loss, lag)
            if (row["split"], row["model"], row["arch"], row["n1"]) != (split, model, arch, n1):
                raise ValueError(f"Score metadata does not match registered arm: {path}")
            if arch != "mlp" and (row["loss"], row["lag"]) != (loss, lag):
                raise ValueError(f"Score metadata does not match registered loss/lag: {path}")
            n, cost, crps = (row[k] for k in ("n", "cost_sum_wei", "crps"))
            if (
                type(n) is not int
                or n <= 0
                or type(cost) is not int
                or cost <= 0
                or not math.isclose(cost / n, row["cost_wei"], rel_tol=1e-12)
                or not math.isfinite(crps)
                or crps < 0
            ):
                raise ValueError(f"Invalid origin-weighted cost or CRPS: {path}")
            metadata = tuple(
                row[k] for k in ("fit_n", "fit_last_height", "first_height", "last_height")
            )
            if (
                not all(type(height) is int for height in metadata)
                or metadata != (fit_n, first + fit_n - 1, eval_first, eval_last)
                or n != eval_last - eval_first + 1
            ):
                raise ValueError(
                    f"Score does not match registered contiguous purged cohort: {path}"
                )
            if model in crps_by_model and not math.isclose(
                crps_by_model[model], crps, rel_tol=1e-12
            ):
                raise ValueError(f"Encoder CRPS differs across kernel grids: {path}")
            crps_by_model[model] = crps
            scores[split, name] = row
            hashes[str(path.relative_to(directory))] = _digest(content)

    records = []
    for name, (arch, loss, lag, n1) in names.items():
        rec = dict(
            name=name, model=model_name(arch, loss, lag), arch=arch, loss=loss, lag=lag, n1=n1
        )
        total_n, total_cost, deltas = 0, 0, []
        for f in folds:
            row, ref = scores[f, name], scores[f, f"mlp_g{n1}"]
            n = row["n"]
            delta = (row["cost_sum_wei"] - ref["cost_sum_wei"]) / n
            rec.update(
                {
                    f"{f}_n": n,
                    f"{f}_cost_wei": row["cost_sum_wei"] / n,
                    f"{f}_mlp_cost_wei": ref["cost_sum_wei"] / n,
                    f"{f}_delta_wei": delta,
                    f"{f}_crps": row["crps"],
                    f"{f}_mlp_crps": ref["crps"],
                }
            )
            total_n += n
            total_cost += row["cost_sum_wei"]
            deltas.append(delta)
        records.append(
            dict(
                **rec,
                n=total_n,
                cost_sum_wei=total_cost,
                pooled_cost_wei=total_cost / total_n,
                worst_delta_wei=max(deltas),
            )
        )
    table = pd.DataFrame(records)
    table["within_tie"] = table.cost_sum_wei <= table.cost_sum_wei.min() + reg["tie_wei"] * table.n
    table = pd.concat(
        [
            table[table.within_tie].sort_values(["worst_delta_wei", "cost_sum_wei", "name"]),
            table[~table.within_tie].sort_values(["cost_sum_wei", "name"]),
        ],
        ignore_index=True,
    )
    table["selected"] = table.index == 0
    return table, hashes


def select(phase, directory=None):
    if phase not in ("gate", "nominate"):
        raise ValueError("Expected gate or nominate")
    directory = data.OUTPUT if directory is None else Path(directory)
    content = (directory / "preregistration.json").read_bytes()
    reg = json.loads(content)
    if data.digest(data.ROOT / reg["protocol"]) != reg["protocol_sha256"]:
        raise ValueError("Registered protocol changed")
    common = dict(
        preregistration_sha256=_digest(content),
        protocol_sha256=reg["protocol_sha256"],
        selection_source_sha256=data.digest(Path(__file__)),
    )
    gate_path = directory / "lag_gate.json"
    if phase == "nominate" and not gate_path.is_file():
        raise ValueError("Record the base-history gate before nomination")
    prior = json.loads(gate_path.read_bytes()) if gate_path.is_file() else {}
    extra = (
        [(prior["arch"], prior["loss"], lag) for lag in reg["conditional_lags"]]
        if prior.get("open")
        else []
    )
    allowed = [f"{model_name(*spec)}_g{n1}" for spec in extra for n1 in reg["grids"]]
    table, hashes = _rank(directory, reg, _roster(reg), allowed_extra=allowed)
    candidate = table.iloc[0].to_dict()
    keys = ("model", "arch", "loss", "lag", "n1", "pooled_cost_wei", "worst_delta_wei")
    lower_cost = [bool(candidate[f"{f}_delta_wei"] < 0) for f in reg["folds"]]
    lower_crps = [bool(candidate[f"{f}_crps"] < candidate[f"{f}_mlp_crps"]) for f in reg["folds"]]
    gate = dict(
        **common,
        winner=candidate["name"],
        **{k: candidate[k] for k in keys},
        open=all(lower_cost + lower_crps),
        lower_cost=lower_cost,
        lower_crps=lower_crps,
        score_sha256=hashes,
    )
    _publish(gate_path, _json(gate))
    if phase == "gate":
        return gate
    if gate["open"]:
        table, hashes = _rank(directory, reg, _roster(reg, extra))
        candidate = table.iloc[0].to_dict()
    csv = table.to_csv(index=False).encode()
    result = dict(
        **common,
        winner=candidate["name"],
        **{k: candidate[k] for k in keys},
        lag_gate_sha256=_digest(_json(gate)),
        ranking_sha256=_digest(csv),
        score_sha256=hashes,
    )
    _publish(directory / "ranking.csv", csv)
    _publish(directory / "nomination.json", _json(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("gate", "nominate"), required=True)
    print(json.dumps(select(parser.parse_args().phase), indent=2))
