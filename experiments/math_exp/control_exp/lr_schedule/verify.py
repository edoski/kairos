"""Cross-check exported tables, independent block resampling and live input prefixes."""

import gzip
import pickle
import platform
import subprocess

import numpy as np
import pandas as pd
import torch

from ..distributional_bellman.research_kernel import encode
from ..epoch_history.data import get_blocks
from ..epoch_history.train import make_model
from ..epoch_history.verify import prefix_signal
from ..paper_timing_ml import digest
from .evaluate import KEYS, checkpoint, choose, identifier
from .prepare import HERE, OLD, OUT, ROOT, SEEDS, load, lock, read, rows_for
from .results import METRICS


def verify_bootstrap(daily, reference):
    # Draw starting days directly, then index daily sums rather than counting multiplicities.
    n = len(daily)
    rng = np.random.default_rng(2026)
    starts = rng.integers(0, n, size=(5000, (n + 2) // 3))
    days = ((starts[:, :, None] + np.arange(3)) % n).reshape(5000, -1)[:, :n]
    size = daily.n.to_numpy()
    den = size[days].sum(1)
    for m in METRICS:
        totals = daily[m].to_numpy() * size
        draws = totals[days].sum(1) / den
        independent = [totals.sum() / size.sum(), *np.percentile(draws, [2.5, 97.5])]
        expected = [reference[f"{m}_{s}"] for s in ["delta", "lo", "hi"]]
        np.testing.assert_allclose(independent, expected, rtol=1e-11, atol=1e-12)


def check_prefixes(split):
    blocks = get_blocks("validation" if split == "selection" else "testing")
    rows = rows_for(blocks, split)
    means = np.load(OLD / "data/full/means.npy")
    checked = 0
    worst = 0.0
    for key in KEYS:
        folder = OUT / identifier(*key)
        state = load(checkpoint(*key))
        model = make_model("activity").eval()
        model.load_state_dict(state["model"])
        with gzip.open(folder / "kernel.pkl.gz", "rb") as f:
            kernel = pickle.load(f)
        decisions = pd.read_parquet(
            folder / f"{split}.parquet",
            columns=["fee_1", "kernel_cell", "signal_first", "signal_tail", "offset"],
        )
        for i in [0, len(rows) // 2, len(rows) - 4]:
            offset = int(decisions.iloc[i].offset)
            for j in range(min(offset, 4)):
                row = rows[i + j]
                prefix = blocks.iloc[row - 19 : row + 1]
                vec = prefix_signal(prefix, model, state, means)
                obs = decisions.iloc[i + j]
                stored = np.array([obs.signal_first, obs.signal_tail])
                error = float(np.abs(vec - stored).max())
                assert error < 1e-6
                worst = max(worst, error)
                band = np.searchsorted(kernel["price_cuts"], obs.fee_1)
                cell = encode(vec[None, :], kernel["kernels"][band]["partition"])[0]
                assert band * 256 + cell == obs.kernel_cell
                checked += 1
    return dict(prefixes=checked, max_signal_error=worst)


def verify():
    torch.set_num_threads(2)
    assert read(OUT / "training_checks.json")["status"] == "PASS"
    assert choose() == read(OUT / "selection.json")
    frames = {
        k: pd.read_csv(OUT / f"{k}.csv", float_precision="round_trip")
        for k in ["curves", "checkpoints", "contrasts", "diagnostics", "daily_100"]
    }
    curves = frames["curves"]
    checkpoints = frames["checkpoints"]
    assert len(curves) == 332 and len(checkpoints) == 32
    assert len(curves[curves.arm == "adaptive"].dropna(subset=["guide_crps"])) == 166
    assert len(curves[curves.arm == "fixed"].dropna(subset=["guide_crps"])) == 8
    for s in SEEDS:
        proof = read(OUT / "training_checks.json")["seeds"][str(s)]
        assert proof["updates"] == 57800
        assert (
            curves[(curves.seed == s) & curves.reduced].epoch.tolist() == proof["cuts_after_epoch"]
        )
        for e, val in proof["fixed_guide_crps"].items():
            f = curves[(curves.seed == s) & (curves.arm == "fixed") & (curves.epoch == int(e))]
            assert abs(f.guide_crps.item() - val) < 1e-10
    live = {}
    for split in ["selection", "replay"]:
        points = checkpoints[checkpoints.split == split]
        values = {}
        for _, row in points.iterrows():
            values[identifier(row.seed, row.arm, row.epoch)] = row
            assert np.isclose(row.total_wei / row.n, row.cost_wei, atol=1e-7, rtol=0)
        values["original"] = values[identifier(2026, "fixed", 18)]
        values["rolling"] = {m: points.iloc[0][f"rolling_{m}"] for m in METRICS[:3]}
        comparisons = frames["contrasts"].query("split==@split")
        for _, row in comparisons.iterrows():
            left, right = values[row.candidate], values[row.reference]
            for m in METRICS:
                v = row[f"{m}_delta"]
                if m not in right:
                    assert pd.isna(v)
                else:
                    tol = 1e-7 if m.endswith("_wei") else 1e-13
                    assert abs(left[m] - right[m] - v) < tol
        for seed in SEEDS:
            one = comparisons[
                (comparisons.test == "same_epoch")
                & (comparisons.seed == seed)
                & comparisons.candidate.str.endswith("e100")
            ].iloc[0]
            daily = frames["daily_100"].query("split==@split and seed==@seed")
            assert daily.n.sum() == one.n and len(daily) == one.days
            verify_bootstrap(daily, one)
            d = frames["diagnostics"].query("split==@split and seed==@seed and test=='same_epoch'")
            d = d[d.candidate == one.candidate].set_index("group")
            for names in [
                ["near", "far"],
                ["same_cell", "different_cell"],
                ["cheaper", "dearer"],
                ["root_switch", "later_switch"],
                ["largest_abs_1pct", "rest_99pct"],
                ["price_Q1", "price_Q2", "price_Q3", "price_Q4"],
            ]:
                rows = d.loc[names]
                assert rows.block_changed.sum() == d.loc["all"].block_changed
                assert (rows.extra_wei.sum() - rows.saved_wei.sum()) / one.n == one.cost_wei_delta
        live[split] = check_prefixes(split)
    paths = [p for p in HERE.iterdir() if p.is_file()]
    paths += [
        p
        for p in OUT.rglob("*")
        if p.is_file() and p.suffix != ".log" and p.name not in {"manifest.json", "latest.pt"}
    ]
    paths += [
        ROOT / "docs/math_dev/math_correction.md",
        OLD / "manifest.json",
        ROOT / "tests/test_lr_schedule.py",
    ]
    paths += [
        HERE.parent / rel
        for rel in [
            "epoch_history/data.py",
            "epoch_history/train.py",
            "epoch_history/evaluate.py",
            "epoch_history/verify.py",
            "paper_ml_features.py",
            "paper_ml_prototypes.py",
            "paper_timing_cohort.py",
            "temporal_bellman/encoders.py",
            "temporal_bellman/kernel.py",
            "distributional_bellman/research_kernel.py",
            "distributional_bellman/sequential.py",
            "predictive_error/train.py",
            "predictive_error/evaluate.py",
            "predictive_error/reduce.py",
            "stopping_metrics.py",
            "continuation_bellman/backward.py",
        ]
    ]
    paths += [checkpoint(*k) for k in KEYS if k[1] == "fixed"]
    manifest = dict(
        status="PASS",
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        platform=platform.platform(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        pandas=pd.__version__,
        cpu_threads=torch.get_num_threads(),
        device="cpu",
        prefixes=live,
        tables={name: len(df) for name, df in frames.items()},
        independent_three_day_intervals=20,
        paired_fixed_archive_rows=8 * (100167 + 321066),
        sha256={str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)},
    )
    lock(OUT / "manifest.json", manifest)
    print("Verified", live, manifest["tables"], flush=True)


if __name__ == "__main__":
    verify()
