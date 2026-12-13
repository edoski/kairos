"""Validation-only selection, frozen historical replay and prospective Ethereum confirmation."""

import argparse
import json
import pickle
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
import torch

from kairos.corpus import load_corpus_blocks
from kairos.min_block_fee import decode_action
from kairos.temporal import FeatureState, transform_feature_rows

from ..paper_kairos_inference import MANIFEST_SHA256, _checked_bytes, _released_model
from ..paper_ml_paths import fee_paths
from ..paper_timing_cohort import (
    DATASET_ID,
    DATASET_SHA256,
    PAPER_WINDOWS,
    load_paper_blocks,
    paper_origins,
)
from ..paper_timing_metrics import rolling_offsets
from ..paper_timing_ml import digest
from ..stopping_metrics import _draw_counts, _levels
from . import combination, sequential
from .capacity import OUTPUT, ROOT, donor_labels, load_fit, predict
from .capacity_validation import scores
from .tree import build_tree, evaluate_tree

HIST = OUTPUT.parent / "paper_stopping"
LOCK = OUTPUT / "selection.json"
SOURCE = Path(__file__).resolve().parent
START = pd.Timestamp("2027-01-01", tz="UTC")
END = pd.Timestamp("2027-02-15", tz="UTC")


def candidates():
    entries = []

    def add(name, family, k=32, b=8, partition="uniform", variant=None):
        path = (
            OUTPUT / "economic" / f"validation_offsets_k{k}_b{b}.parquet"
            if family == "economic"
            else OUTPUT / f"{name}_validation.parquet"
        )
        entries.append(
            dict(
                name=name,
                family=family,
                k=k,
                bins=b,
                partition=partition,
                column=variant or "offset",
                validation=str(path.relative_to(ROOT)),
            )
        )

    for part, bases in (("uniform", (4, 8, 16, 32)), ("quantile", (16, 32)), ("pooled32", (32,))):
        for b in bases:
            add(f"resolution_{part}_{b}", "prototype", b=b, partition=part)
    for k, b in ((64, 8), (128, 8), (64, 16)):
        add(f"capacity_K{k}_B{b}", "prototype", k=k, b=b)
    for b in (8, 16):
        add(f"capacity_vol_K64_B{b}_uniform", "volatility", k=64, b=b)
    for k, b, variants in (
        (32, 8, ("control", "price", "l1_t005", "l4_t005", "l1_t020", "l4_t020")),
        (32, 16, ("control", "l4_t005")),
        (64, 16, ("control", "l4_t005")),
    ):
        for variant in variants:
            add(f"economic_{k}_b{b}_{variant}", "economic", k, b, variant=variant)
    for n1, n2 in sequential.CONFIGS:
        add(f"sequential_{n1}x{n2}", "sequential")
    for name in ("combination_32", "combination_64", "combination_64_price"):
        add(name, "combination", k=int(name.split("_")[1]))
    for conf in entries:
        if conf["family"] in {"sequential", "combination"}:
            conf.pop("bins")
            conf.pop("partition")
    return entries


def infer(blocks, rows, train_blocks, spec):
    k, family, name = spec["k"], spec["family"], spec["name"]
    if family in {"sequential", "combination"}:
        with (OUTPUT / f"{name}.pkl").open("rb") as stream:
            kernel = pickle.load(stream)
        fit = combination.load_encoder(kernel) if family == "combination" else load_fit(32)
        x = sequential.signals(blocks, np.arange(rows[0], rows[-1] + 4), fit)
        if family == "combination":
            return combination.run(blocks, rows, x, kernel)
        return sequential.replay(blocks, rows, x, kernel)[0]
    fit = load_fit(k)
    if family == "economic":
        with (OUTPUT / "economic" / f"k{k}_{spec['column']}.pkl").open("rb") as stream:
            fit = pickle.load(stream)
    labels = donor_labels(train_blocks, fit)
    weights = predict(blocks, rows, fit)
    if family == "volatility":
        from .capacity_conditional import conditional_bank, conditional_weights, volatility

        labels, counts, edges = conditional_bank(train_blocks, fit)
        weights = conditional_weights(
            weights, counts, np.searchsorted(edges, volatility(blocks, rows), side="right")
        )
    tree = build_tree(train_blocks, labels, spec["bins"], spec["partition"])
    return evaluate_tree(blocks, rows, weights, tree)


def mark_inputs(roster):
    old = json.loads((HIST / "validation_lock.json").read_text())["sha256"]
    for relative, expected in old.items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Original frozen input changed: {relative}")
    files = {p for p in SOURCE.glob("*.py") if p.name != "sequential_mc.py"} | {
        ROOT / f for f in old
    }
    files.update(ROOT / entry["validation"] for entry in roster)
    for pattern in (
        "fit_*.json",
        "fit_*.pkl",
        "labels_*.npy",
        "combination_*.pkl",
        "sequential_*.pkl",
        "economic/*.pkl",
        "economic/*.json",
        "mc_validation.csv",
        "mc_variance_validation.csv",
        "mc_integer_reference_validation.csv",
    ):
        files.update(OUTPUT.glob(pattern))
    files.update(
        SOURCE.parent / f
        for f in (
            "paper_timing_ml.py",
            "stopping_metrics.py",
            "inclusion_boosting.py",
            "paper_timing_cohort.py",
        )
    )
    files.update(ROOT / "src/kairos" / f for f in ("config.py", "corpus.py", "observations.py"))
    files.add(ROOT / "uv.lock")
    files.add(HIST / "validation_lock.json")
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def verify_lock():
    lock = json.loads(LOCK.read_text())
    for name, expected in lock["sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen file changed: {name}")
    return lock


def freeze(blocks):
    if LOCK.exists():
        return verify_lock()
    rows = paper_origins(blocks, "validation")
    heights = blocks.block_number.to_numpy()[rows]
    fees = fee_paths(blocks, rows)
    roster = candidates()
    table = []
    for spec in roster:
        evidence = pd.read_parquet(ROOT / spec["validation"])
        np.testing.assert_array_equal(evidence.parent_height, heights)
        frame = pd.DataFrame(
            dict(offset=evidence[spec["column"]], expected_wei=evidence.get("expected_wei", np.nan))
        )
        if spec["family"] == "economic":
            stored = pd.read_csv(
                OUTPUT / "economic" / f"validation_scores_k{spec['k']}_b{spec['bins']}.csv"
            )
            expected = stored.set_index("name").loc[spec["column"], "expected_wei"]
            frame["expected_wei"] = expected  # Only the mean is reported in this ablation table.
        row = dict(name=spec["name"], family=spec["family"], **scores(fees, frame))
        row["sum_selected_wei"] = int(fees[np.arange(len(rows)), frame.offset - 1].sum())
        table.append(row)
    rank = pd.DataFrame(table).sort_values(["sum_selected_wei", "name"])
    rank.to_csv(OUTPUT / "validation_ranking.csv", index=False)
    winner = next(c for c in roster if c["name"] == rank.iloc[0]["name"])
    recalculated = infer(blocks, rows, blocks, winner)
    frozen_val = pd.read_parquet(ROOT / winner["validation"])
    np.testing.assert_array_equal(recalculated.offset, frozen_val[winner["column"]])
    hashes = mark_inputs(roster)
    rank_file = OUTPUT / "validation_ranking.csv"
    hashes[str(rank_file.relative_to(ROOT))] = digest(rank_file)
    lock = dict(
        freeze_utc=datetime.now(UTC).isoformat(),
        winner=winner,
        metric="Minimum total realized integer wei/gas on 150405 validation parents, then name",
        validation_mean_wei=rank.iloc[0].cost_wei,
        windows=PAPER_WINDOWS,
        data_sha256=DATASET_SHA256,
        integration="deterministic; no simulation draws at replay",
        monte_carlo=dict(
            diagnostic_only=True, sizes=[256, 1024, 4096, 16384], seeds=[2026, 2027, 2028]
        ),
        policy="hard minimum, send on tie, five opportunities, guaranteed inclusion, zero priority",
        confirmation=dict(
            start=START.isoformat(),
            end_exclusive=END.isoformat(),
            primary="candidate minus KAIROS rolling",
            success="upper endpoint of paired 95% UTC-day cost interval < 0",
            second_comparator="archived 32-prototype four-bin Bellman",
            bootstrap_days=5000,
            seed=2026,
            moving_block_sensitivity_days=3,
        ),
        roster=roster,
        sha256=hashes,
    )
    if winner["family"] == "combination":
        model_path = OUTPUT / f"{winner['name']}.pkl"
        with model_path.open("rb") as stream:
            model = pickle.load(stream)
        kernel = model["kernels"][0]
        lock["frozen_model"] = dict(
            encoder=model["fit"],
            transition=str(model_path.relative_to(ROOT)),
            prototypes=winner["k"],
            training_seed=2026,
            price_cuts_wei=list(model["price_cuts"]),
            first_signal_bins=1 + len(kernel["cuts1"]),
            second_signal_bins=1 + kernel["cuts2"].shape[1],
            gas_marks=len(kernel["used"]),
            integration_draws=0,
            pricing="integer EIP-1559, certified signs and exact recursion for ambiguous ties",
        )
    with LOCK.open("x") as stream:
        json.dump(lock, stream, indent=2)
        stream.write("\n")
    return lock


@torch.inference_mode()
def benchmark(source, heights):
    assets = ROOT / "app/assets/models"
    manifest = json.loads(_checked_bytes(assets / "manifest.json", MANIFEST_SHA256))["chains"][
        "ethereum"
    ]
    ctx = manifest["context_blocks"]
    support = source.select_range(int(heights[0]) - ctx, int(heights[-1]) + 3)
    desc = manifest["features"]
    data = transform_feature_rows(
        support,
        ordered_features=tuple(f["name"] for f in desc),
        state=FeatureState(
            means=tuple(f["mean"] for f in desc),
            standard_deviations=tuple(f["standard_deviation"] for f in desc),
        ),
    )
    x = torch.from_numpy(data).unfold(0, ctx, 1).transpose(1, 2)
    decisions = {}
    for k in (5, 4, 3, 2):
        model = _released_model(assets, k, x.shape[-1])
        decisions[k] = (
            np.concatenate(
                [
                    decode_action(model(batch.contiguous())).numpy()
                    for batch in x[: len(heights) + 5 - k].split(256)
                ]
            )
            + 1
        )
    return rolling_offsets(decisions, np.arange(len(heights)))


def paired(daily):
    metrics = ["selected_wei", "savings_pct", "accuracy_pct", "regret_wei"]
    by = {law: f.set_index("date").sort_index() for law, f in daily.groupby("law")}
    out = []
    for a, b in (("winner", "kairos"), ("winner", "previous"), ("previous", "kairos")):
        n = by[a].n
        pd.testing.assert_series_equal(n, by[b].n)
        if (pd.to_datetime(n.index).to_series().diff().iloc[1:].dt.days != 1).any():
            raise ValueError("Nonconsecutive UTC days")
        data = (by[a][metrics] - by[b][metrics]).to_numpy()
        point = np.average(data, weights=n, axis=0)
        for span in (1, 3):
            draws = _draw_counts(len(n), span, 5000, 2026) * n.to_numpy()
            ci = np.quantile(
                (draws @ data) / draws.sum(axis=1, keepdims=True), [0.025, 0.975], axis=0
            )
            for i, metric in enumerate(metrics):
                out.append(
                    dict(
                        candidate=a,
                        reference=b,
                        metric=metric,
                        span=span,
                        days=len(n),
                        delta=point[i],
                        lower=ci[0, i],
                        upper=ci[1, i],
                    )
                )
    return pd.DataFrame(out)


def evaluate(blocks, rows, training, source, role, winner, output):
    output.mkdir(exist_ok=True, parents=True)
    heights = blocks.block_number.to_numpy()[rows]
    fees = fee_paths(blocks, rows)
    indices = np.arange(rows[0], rows[-1] + 5)
    np.testing.assert_array_equal(
        combination.immediate(blocks, indices), blocks.base_fee_per_gas.to_numpy()[indices + 1]
    )
    chosen = infer(blocks, rows, training, winner)
    baseline = infer(blocks, rows, training, candidates()[0])
    kairos = benchmark(source, heights)
    when = blocks.timestamp.to_numpy()[rows]
    if role in PAPER_WINDOWS:
        archive = pd.read_parquet(
            HIST / f"archive_{role}.parquet",
            columns=[
                "parent_height",
                "timestamp_utc_s",
                "kairos_rolling",
                *[f"base_plus_{i}_wei" for i in range(1, 6)],
            ],
        )
        np.testing.assert_array_equal(heights, archive.parent_height)
        np.testing.assert_array_equal(when, archive.timestamp_utc_s)
        np.testing.assert_array_equal(fees, archive.iloc[:, 3:])
        np.testing.assert_array_equal(kairos, archive.kairos_rolling)
        prev = pd.read_parquet(
            HIST / f"ml_{role}.parquet",
            columns=["parent_height", "prototype_conditional__bellman__offset"],
        )
        np.testing.assert_array_equal(heights, prev.parent_height)
        np.testing.assert_array_equal(baseline.offset, prev.iloc[:, 1])
    train = paper_origins(training, "training")
    cuts = np.quantile(combination.immediate(training, train[::3]), [0.25, 0.5, 0.75])
    band = 1 + np.searchsorted(cuts, fees[:, 0])
    choices = {
        ("winner", "bellman"): chosen.offset,
        ("previous", "bellman"): baseline.offset,
        ("kairos", "rolling"): kairos,
    }
    exp = {
        ("winner", "bellman"): chosen.expected_wei,
        ("previous", "bellman"): baseline.expected_wei,
    }
    summary, daily, prices = _levels(fees, when, band, choices, exp)
    pct = prices.groupby("law").n.transform("sum")
    ref = prices.query("law=='kairos'").set_index("band").selected_wei
    prices["delta_vs_kairos_wei"] = prices.selected_wei - prices.band.map(ref)
    prices["contribution_wei"] = prices.delta_vs_kairos_wei * prices.n / pct
    prices[["cut25_train", "cut50_train", "cut75_train"]] = cuts
    fullness = 2 * blocks.gas_used.to_numpy() / blocks.gas_limit.to_numpy()
    cuts_x = np.quantile(
        2 * training.gas_used.to_numpy()[train[::3]] / training.gas_limit.to_numpy()[train[::3]],
        [1 / 3, 2 / 3],
    )
    _, _, regimes = _levels(fees, when, 1 + np.searchsorted(cuts_x, fullness[rows]), choices, exp)
    sensitivity = []
    for a, b in (("winner", "kairos"), ("winner", "previous")):
        da = daily.query("law==@a").set_index("date")
        db = daily.query("law==@b").set_index("date")
        for group, sub in da.groupby(np.arange(len(da)) // 7):
            sensitivity.append(
                dict(
                    candidate=a,
                    reference=b,
                    week=group + 1,
                    start=sub.index[0],
                    end=sub.index[-1],
                    n=sub.n.sum(),
                    delta_wei=np.average(
                        sub.selected_wei - db.loc[sub.index, "selected_wei"], weights=sub.n
                    ),
                )
            )
    decisions = pd.DataFrame(
        dict(
            parent_height=heights,
            timestamp_utc_s=when,
            winner=chosen.offset,
            previous=baseline.offset,
            kairos=kairos,
            expected_wei=chosen.expected_wei,
            integer_fallbacks=chosen.get("integer_fallbacks", np.nan),
        )
    )
    for i in range(5):
        decisions[f"base_plus_{i + 1}_wei"] = fees[:, i]
    decisions.to_parquet(output / f"decisions_{role}.parquet", index=False)
    for name, frame in (
        ("scores", summary),
        ("paired", paired(daily)),
        ("daily", daily),
        ("price", prices),
        ("fullness", regimes),
        ("weeks", pd.DataFrame(sensitivity)),
    ):
        frame.to_csv(output / f"{name}_{role}.csv", index=False)
    print(
        summary[["law", "n", "selected_wei", "savings_pct", "accuracy_pct"]].to_string(index=False),
        flush=True,
    )


def prospective_rows(blocks):
    h, ts = blocks.block_number.to_numpy(), blocks.timestamp.to_numpy()
    left, right = np.searchsorted(ts, [int(START.timestamp()), int(END.timestamp())])
    if (
        left < 20
        or right + 4 >= len(ts)
        or right <= left
        or ts[left - 1] >= START.timestamp()
        or ts[right] < END.timestamp()
        or np.any(np.diff(ts[left - 20 : right + 5]) <= 0)
        or np.any(np.diff(h[left - 20 : right + 5]) != 1)
    ):
        raise ValueError(
            "Need verified contiguous history, both UTC boundaries and all five outcomes"
        )
    days = np.unique(ts[left:right] // 86400)
    if len(days) != (END - START).days:
        raise ValueError("Incomplete prospective UTC days")
    return np.arange(left, right)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "validation", "historical", "prospective"])
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--corpus-id", type=UUID)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train = load_paper_blocks(ROOT)
    if args.stage == "freeze":
        print(freeze(train)["winner"])
        return
    lock = verify_lock()
    if args.stage == "prospective":
        if not (args.corpus_root and args.corpus_id) or args.corpus_id == UUID(DATASET_ID):
            parser.error("Provide the independent Blockweaver corpus root and UUID")
        source = load_corpus_blocks(args.corpus_root, args.corpus_id)
        if source.chain_id != 1:
            raise ValueError("Confirmation requires Ethereum mainnet")
        blocks = source.to_polars().to_pandas()
        rows = prospective_rows(blocks)
        role = "confirmation"
        output = OUTPUT / "prospective" / str(args.corpus_id)
    else:
        source = load_corpus_blocks(ROOT / "outputs/zenodo-22094893", UUID(DATASET_ID))
        role = "testing" if args.stage == "historical" else "validation"
        blocks, rows, output = train, paper_origins(train, role), OUTPUT
    evaluate(blocks, rows, train, source, role, lock["winner"], output)
    if lock["winner"]["family"] == "combination":
        with (OUTPUT / f"{lock['winner']['name']}.pkl").open("rb") as stream:
            model = pickle.load(stream)
        x = sequential.signals(blocks, rows, combination.load_encoder(model))
        fc, dep = combination.forecast(blocks, rows, x, model)
        fc.to_csv(output / f"forecast_{role}.csv", index=False)
        dep.to_csv(output / f"dependence_{role}.csv", index=False)
    inputs = dict(
        lock_sha256=digest(LOCK),
        role=role,
        utc=datetime.now(UTC).isoformat(),
        first_parent=int(blocks.block_number.iloc[rows[0]]),
        last_parent=int(blocks.block_number.iloc[rows[-1]]),
        n=len(rows),
        corpus_id=str(args.corpus_id) if role == "confirmation" else DATASET_ID,
    )
    if role == "confirmation":
        inputs["corpus_sha256"] = digest(
            args.corpus_root / "datasets" / str(args.corpus_id) / "blocks.parquet"
        )
    (output / f"replay_{role}.json").write_text(json.dumps(inputs, indent=2) + "\n")


if __name__ == "__main__":
    main()
