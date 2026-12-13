"""Lock chronological selection, then reduce and independently check the paired replays."""

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..distributional_bellman.capacity import ROOT
from ..paper_timing_ml import digest
from ..stopping_metrics import _draw_counts
from .evaluate import FEE, OUT

HERE = Path(__file__).parent
PLAN = json.loads((HERE / "protocol.json").read_text())
KEYS = ["window", "arch", "seed", "checkpoint"]


def milestones():
    for window in ("full", "30d", "90d"):
        seeds = (2026, 2027) if window == "full" else (2026,)
        names = (
            [f"e{i:03}" for i in PLAN["full_epochs"]] if window == "full" else ["e018", "u010404"]
        )
        for arch in PLAN["architectures"]:
            for seed in seeds:
                for name in names:
                    yield OUT / window / arch / f"s{seed}" / (name + ".pt")


def evidence(path, role):
    return path.parent / f"{path.stem}_{role}"


def lock():
    hashes = {}
    score = {}
    for pt in milestones():
        folder = evidence(pt, "validation")
        metrics = folder / "metrics.csv"
        manifest = folder / "manifest.json"
        m = json.loads(manifest.read_text())
        for file in (pt, metrics, manifest):
            hashes[str(file.relative_to(ROOT))] = digest(file)
        if m["checkpoint_sha256"] != digest(pt) or m["files"][metrics.name] != digest(metrics):
            raise ValueError(f"Checkpoint/score mismatch for {pt}")
        cost = pd.read_csv(metrics).iloc[0]
        if cost.n != PLAN["validation"][1] - PLAN["validation"][0] + 1 or cost.role != "validation":
            raise ValueError("Invalid selection cohort")
        if cost.seed == PLAN["primary_seed"]:
            score[str(pt.relative_to(ROOT))] = int(cost.total_wei)

    def minimum(paths):
        return min(paths, key=lambda p: (score[p], p))

    selected = minimum(score)
    by_arch = {a: minimum(p for p in score if f"/full/{a}/" in p) for a in PLAN["architectures"]}
    selection = dict(
        role="validation",
        primary_seed=PLAN["primary_seed"],
        n=int(cost.n),
        protocol_sha256=digest(HERE / "protocol.json"),
        selected=selected,
        full_by_arch=by_arch,
        validation_totals_wei=score,
        sha256=hashes,
    )
    target = OUT / "selection.json"
    if target.exists():
        existing = json.loads(target.read_text())
        selection["locked_at_utc"] = existing["locked_at_utc"]
        if existing != selection:
            raise ValueError("Different selection already exists")
    else:
        selection["locked_at_utc"] = datetime.now(UTC).isoformat()
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(selection, indent=2) + "\n")
        tmp.replace(target)
    return selection


def daily_pair(delta, ts, span=3):
    day, starts, n = np.unique(ts // 86400, return_index=True, return_counts=True)
    assert np.all(np.diff(day) == 1) and np.all(np.diff(ts) > 0)
    sums = np.add.reduceat(delta, starts)
    draws = _draw_counts(len(day), span, 5000, 2026)
    lo, hi = np.quantile((draws @ sums) / (draws @ n), [0.025, 0.975])
    return dict(delta_wei=delta.sum() / n.sum(), lo_wei=lo, hi_wei=hi)


def read_decisions(path, role):
    cols = ["parent_height", "timestamp", *FEE, "offset", "cost_wei", "rolling_offset"]
    return pd.read_parquet(evidence(path, role) / "decisions.parquet", columns=cols)


def paired_forecasts(a, b, keys):
    np.testing.assert_array_equal(a[["utc_day", "n"]], b[["utc_day", "n"]])
    n = a.n.to_numpy()
    draws = _draw_counts(len(n), 3, 5000, 2026)
    sample_n = draws @ n
    records = []
    for metric, source in (("crps", "crps_sum"), ("rmse", "sse"), ("encoder_rmse", "encoder_sse")):
        cols = [f"{source}_{h}" for h in range(1, 5)]
        left, right = a[cols].to_numpy(), b[cols].to_numpy()
        # h=0 pools all four horizons, weighting each equally.
        left = np.column_stack((left.mean(1), left))
        right = np.column_stack((right.mean(1), right))

        def score(totals, counts, metric=metric):
            mean = totals / counts
            return mean if metric == "crps" else np.sqrt(mean)

        delta = score(left.sum(0), n.sum()) - score(right.sum(0), n.sum())
        samples = score(draws @ left, sample_n[:, None]) - score(draws @ right, sample_n[:, None])
        lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
        records.extend(
            dict(**keys, metric=metric, horizon=h, delta=delta[h], lo=lo[h], hi=hi[h])
            for h in range(5)
        )
    return records


def window_comparisons(role):
    result = []
    for arch in PLAN["architectures"]:
        full = OUT / "full" / arch / "s2026/e018.pt"
        for budget, name in (("18_epochs", "e018.pt"), ("10404_updates", "u010404.pt")):
            versions = dict(full=read_decisions(full, role))
            for w in ("30d", "90d"):
                versions[w] = read_decisions(OUT / w / arch / "s2026" / name, role)
            for smaller, larger in combinations(("30d", "90d", "full"), 2):
                a, b = versions[larger], versions[smaller]
                np.testing.assert_array_equal(a.iloc[:, :7], b.iloc[:, :7])
                delta = (a.cost_wei - b.cost_wei).to_numpy()
                result.append(
                    dict(
                        arch=arch,
                        budget=budget,
                        role=role,
                        smaller=smaller,
                        larger=larger,
                        n=len(delta),
                        **daily_pair(delta, a.timestamp.to_numpy()),
                    )
                )
    return result


def summarize():
    selection = lock()
    checkpoints = list(milestones())
    history, resources, decisions, forecasts, contrasts, diagnostics, windows = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    forecast_contrasts = []
    for directory in sorted({p.parent for p in checkpoints}):
        traj = json.loads((directory / "trajectory.json").read_text())
        cfg = traj["contract"]
        keys = {c: cfg[c] for c in ("arch", "window", "seed")}
        for row in traj["history"]:
            history.append({**keys, **row})
        resources.append(
            dict(
                **keys,
                parameters=traj["parameter_count"],
                n_train=cfg["n"],
                updates=traj["history"][-1]["updates"],
                prep_s=traj["prepare_seconds"],
                epoch_seconds=sum(r["seconds"] for r in traj["history"]),
                peak_rss_bytes=traj["peak_rss_bytes"],
            )
        )
    for role in ("validation", "testing"):
        windows.extend(window_comparisons(role))
        for path in checkpoints:
            folder = evidence(path, role)
            manifest = json.loads((folder / "manifest.json").read_text())
            for name, sha in manifest["files"].items():
                if digest(folder / name) != sha:
                    raise ValueError(f"Changed evidence: {folder / name}")
            summary = pd.read_csv(folder / "metrics.csv").iloc[0].to_dict()
            scored = read_decisions(path, role)
            fees = scored[FEE].to_numpy()
            offsets = scored.offset.to_numpy()
            assert np.all((offsets >= 1) & (offsets <= 5))
            selected = fees[np.arange(len(scored)), offsets - 1]
            np.testing.assert_array_equal(selected, scored.cost_wei)
            assert int(selected.sum()) == summary["total_wei"]
            np.testing.assert_allclose(
                [
                    selected.mean(),
                    (selected - fees.min(1)).mean(),
                    (offsets == fees.argmin(1) + 1).mean(),
                ],
                [summary[c] for c in ("cost_wei", "regret_wei", "accuracy")],
                atol=1e-6,
                rtol=0,
            )
            state = torch.load(path, weights_only=True, map_location="cpu")
            cfg, last = state["contract"], state["history"][-1]
            frac = last["epoch"] - 1 + last["seen"] / cfg["n"]
            summary.update(
                n_train=cfg["n"],
                epochs=frac,
                updates=state["updates"],
                train_loss=last["loss"],
                complete_epoch_loss=last["epoch_complete"],
                fit_epoch_seconds=sum(r["seconds"] for r in state["history"]),
                fit_peak_rss_bytes=max(r["peak_rss_bytes"] for r in state["history"]),
                eval_seconds=manifest["seconds"],
                eval_peak_rss_bytes=manifest["peak_rss_bytes"],
                selected=str(path.relative_to(ROOT)) == selection["selected"],
            )
            fc = pd.read_csv(folder / "forecast.csv")
            assert fc.horizon.tolist() == [1, 2, 3, 4]
            forecasts.append(fc)
            # Verify horizon scores via an independent reduction of the daily sums.
            daily = pd.read_csv(folder / "forecast_daily.csv")
            assert daily.n.sum() == len(scored)
            for metric, prefix, power in (
                ("rmse", "sse", 0.5),
                ("crps", "crps_sum", 1),
                ("encoder_rmse", "encoder_sse", 0.5),
            ):
                recalculated = (
                    daily[[f"{prefix}_{h}" for h in range(1, 5)]].sum().to_numpy() / len(scored)
                ) ** power
                np.testing.assert_allclose(recalculated, fc[metric], atol=1e-12, rtol=0)
            summary["mean_crps"] = fc.crps.mean()
            summary["kernel_pooled_rmse"] = np.sqrt(fc.mse.mean())
            summary["encoder_pooled_rmse"] = np.sqrt((fc.encoder_rmse**2).mean())
            pairs = pd.read_csv(folder / "paired.csv")
            contrasts.append(pairs)
            earlier = path.parent / "e018.pt"
            forecast_refs = {"e018": earlier}
            if summary["window"] != "full":
                forecast_refs["full_e018"] = OUT / "full" / summary["arch"] / "s2026/e018.pt"
            for name, ref in forecast_refs.items():
                reference_days = pd.read_csv(evidence(ref, role) / "forecast_daily.csv")
                keys = {k: summary[k] for k in KEYS}
                forecast_contrasts.extend(
                    paired_forecasts(daily, reference_days, dict(**keys, role=role, reference=name))
                )
            base = read_decisions(earlier, role)
            np.testing.assert_array_equal(base.iloc[:, :7], scored.iloc[:, :7])
            rolling = fees[np.arange(len(scored)), scored.rolling_offset - 1]
            for ref, cost in (("kairos", rolling), ("e018", base.cost_wei.to_numpy())):
                check = daily_pair(selected - cost, scored.timestamp.to_numpy())
                pair = pairs[(pairs.reference == ref) & (pairs.span_days == 3)].iloc[0]
                for col, value in check.items():
                    np.testing.assert_allclose(value, pair[col], atol=1e-8, rtol=0)
                    summary[f"{ref}_{col}"] = value
                weekly = daily_pair(selected - cost, scored.timestamp.to_numpy(), span=7)
                contrasts.append(pd.DataFrame([{**pair.to_dict(), **weekly, "span_days": 7}]))
            d = pd.read_csv(folder / "diagnostics.csv")
            diagnostics.append(d)
            own = d[d.reference == "e018"].set_index("group")
            for c in (
                "first_action_changed",
                "offset_changed",
                "cheaper",
                "dearer",
                "saved_wei",
                "extra_wei",
                "mean_abs_margin_shift",
            ):
                summary[c] = own.loc["all", c]
            summary["changed_cells"] = own.loc["changed_cell", "n"]
            assert own.loc["all", "extra_wei"] - own.loc["all", "saved_wei"] == int(
                (selected - base.cost_wei).sum()
            )
            decisions.append(summary)
    for name, frame in (
        ("decision_table", pd.DataFrame(decisions)),
        ("forecast", pd.concat(forecasts)),
        ("paired_cost", pd.concat(contrasts)),
        ("diagnostics", pd.concat(diagnostics)),
        ("history_contrasts", pd.DataFrame(windows)),
        ("loss_by_epoch", pd.DataFrame(history)),
        ("resources", pd.DataFrame(resources)),
        ("paired_forecast", pd.DataFrame(forecast_contrasts)),
    ):
        frame.to_csv(OUT / f"{name}.csv", index=False)
    print(
        f"Verified {len(decisions)} checkpoint/role combinations "
        f"and {sum(map(len, forecasts))} horizon scores."
    )


def manifest():
    import subprocess
    from importlib.metadata import version

    files = sorted(p for p in HERE.iterdir() if p.is_file())
    files += sorted(
        p
        for p in OUT.iterdir()
        if p.suffix in (".png", ".csv", ".json") and p.name != "manifest.json"
    )
    files += sorted(OUT.glob("data/*/manifest.json"))
    files += sorted(OUT.glob("*/*/s*/trajectory.json"))
    files += sorted(OUT.glob("*/*/s*/*/manifest.json"))
    files += sorted(OUT.glob("*/*/s*/archive_at_18.json"))
    files += sorted(OUT.glob("archive_replay/*/*/manifest.json"))
    files += [
        ROOT / "docs/math_dev/epoche_e_storico.md",
        ROOT / "tests/test_epoch_history_training.py",
    ]
    files += sorted(OUT.glob("logs/tests.log"))
    frozen = ROOT / "docs/math_dev/manifest_conferma_timing.json"
    result = dict(
        branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        platform=platform.platform(),
        python=sys.version,
        runtime={
            p: version(p) for p in ("torch", "numpy", "pandas", "pyarrow", "blockweaver", "scipy")
        },
        device=dict(
            training="cpu",
            torch_threads=2,
            mps=torch.backends.mps.is_available(),
            cuda=torch.cuda.is_available(),
        ),
        paper_freeze_sha256=digest(frozen),
        raw_source=json.loads(frozen.read_text())["raw"],
        plan=PLAN,
        cohort_metadata=[
            str(p.relative_to(ROOT)) for p in sorted(OUT.glob("data/*/manifest.json"))
        ],
        reproduction="bash experiments/math_exp/control_exp/epoch_history/run.sh",
        sha256={str(p.relative_to(ROOT)): digest(p) for p in files},
    )
    (OUT / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "summarize", "manifest"))
    {"lock": lock, "summarize": summarize, "manifest": manifest}[parser.parse_args().stage]()
