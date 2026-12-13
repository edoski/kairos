"""One-time materialization from the published training tape. No optimizer or refit of networks."""

import gzip
import json
import pickle
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from blockweaver import open_dataset

from ..distributional_bellman import research_kernel, sequential
from ..distributional_bellman.combination import immediate
from ..paper_kairos_inference import MANIFEST_SHA256, PTE_SHA256
from ..paper_ml_features import feature_names
from ..paper_timing_cohort import DATASET_ID, DATASET_SHA256, PAPER_WINDOWS, paper_origins
from ..paper_timing_ml import digest
from ..predictive_error.audit import DEST, LOCK, OUTPUT, RESULTS, ROOT, frozen
from ..predictive_error.evaluate import distribution
from ..predictive_error.train import ARMS, PROTOCOL, design
from ..temporal_bellman.data import prefix_codebook
from ..temporal_bellman.encoders import _digest, _stats

HERE = Path(__file__).resolve().parent
DOCS = ROOT / "docs/math_dev"
MANIFEST = DOCS / "manifest_conferma_timing.json"
OUT = DEST.parent / "timing_confirmation"
TAPE = ROOT / "outputs/zenodo-22094893/datasets" / DATASET_ID
ASSETS = ROOT / "app/assets/models"
VAL = DEST / "validation"
TEST = DEST / "testing"
WINNER = RESULTS / "winner.pkl"
BELL = ("activity", "tcn", "base")
WINDOW = ("2026-06-08", "2026-06-11")
CUTS = [40966708, 88980431, 189159886]


def read(path):
    return json.loads(path.read_text())


def sha(paths):
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def verify(hashes):
    for name, value in hashes.items():
        path = ROOT / name
        if not path.is_file() or digest(path) != value:
            raise ValueError(f"Missing file or changed SHA-256: {path}")


def versions():
    names = ("numpy", "pandas", "polars", "torch", "scipy", "pyarrow", "blockweaver", "pydantic")
    return {"python": platform.python_version(), **{name: version(name) for name in names}}


def corpus():
    ds = open_dataset(TAPE)
    if (
        str(ds.dataset_id) != DATASET_ID
        or ds.chain_id != 1
        or digest(ds.data_path) != DATASET_SHA256
    ):
        raise ValueError("Unexpected Ethereum corpus")
    return ds.data_path


def training():
    first, last = PAPER_WINDOWS["training"]
    blocks = pd.read_parquet(
        corpus(), filters=[("block_number", ">=", first - 20), ("block_number", "<=", last + 5)]
    ).reset_index(drop=True)
    rows = paper_origins(blocks, "training")
    fit, labels = prefix_codebook(blocks, rows)
    # Bind both checkpoints to the exact training design, labels and donor statistics.
    seq, static = design(blocks, rows[0], rows[-1])
    lib = fit["library"]
    contracts = {}
    for arm in ("activity", "tcn"):
        ck = torch.load(VAL / f"{arm}.pt", map_location="cpu", weights_only=True)
        if arm == "tcn":
            seq[:, 1:] = 0
        contract = ck["contract"]
        assert ck["epoch"] == 18 and contract["seed"] == 2026 and contract["loss"] == "original"
        assert contract["code"] == digest(HERE.parent / "temporal_bellman/encoders.py")
        assert contract["inputs"] == _digest(
            seq, static[19:], lib["paths"].astype("f4"), labels, lib["variogram"].astype("f4")
        )
        for field, (loc, scale) in zip(("sequence", "static"), ck["stats"], strict=True):
            assert (
                torch.all(scale > 0) and torch.isfinite(loc).all() and torch.isfinite(scale).all()
            )
            if field == "sequence":
                expected = _stats(torch.from_numpy(seq))
                torch.testing.assert_close((loc, scale), expected, rtol=0, atol=1e-6)
            if field == "static":
                for name, tensor in (("loc", loc), ("scale", scale)):
                    torch.testing.assert_close(tensor, fit[name], rtol=0, atol=1e-6)
        contracts[arm] = dict(epoch=ck["epoch"], **contract)
        print(f"PASS {arm} training fingerprint and scalers", flush=True)
    return blocks, rows, contracts


def kernels(folder):
    blocks, rows, contracts = training()
    fees = immediate(blocks, rows)
    bands = np.searchsorted(CUTS, fees)
    proof = {}
    for arm in BELL:
        data = np.load(VAL / f"{arm}_train.npy", mmap_mode="r")
        candidate = research_kernel.fit_model(blocks, rows, data, {"n1": 64})
        np.testing.assert_array_equal(candidate["price_cuts"], CUTS)
        if arm == "base":
            saved = frozen(WINNER)
            np.testing.assert_array_equal(saved["price_cuts"], CUTS)
        for b, k in enumerate(candidate["kernels"]):
            # Second count using the simpler ordinal-grid implementation, cell by cell.
            other = sequential.fit_kernel(blocks, rows, data[:, :2], 64, 4, mask=bands == b)
            for key, value in other.items():
                source = "partition" if key.startswith("cuts") else None
                np.testing.assert_array_equal(value, (k[source] if source else k)[key])
                if arm == "base":
                    ref = saved["kernels"][b]
                    np.testing.assert_array_equal(value, (ref[source] if source else ref)[key])
            np.testing.assert_array_equal(k["partition"]["mapping"], np.arange(256))
        with np.load(VAL / "evidence.npz") as reference:
            laws = [distribution(k) for k in candidate["kernels"]]
            errors = {}
            for name, tables in zip(("law", "marks", "vs"), zip(*laws, strict=True), strict=True):
                actual = np.concatenate(tables)
                expected = reference[f"{arm}_{name}"]
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=False)
                errors[name] = float(np.max(np.abs(actual - expected)))
        proof[arm] = dict(
            joint_cells_equal=sum(k["prob"].size for k in candidate["kernels"]),
            validation_max_abs=errors,
            states_by_band=[len(k["counts"]) for k in candidate["kernels"]],
        )
        if arm in ARMS:
            dest = folder / f"{arm}.pkl.gz"
            with dest.open("xb") as file, gzip.GzipFile(fileobj=file, mode="wb", mtime=0) as stream:
                pickle.dump(candidate, stream, protocol=5)
        print(f"PASS {arm} kernel", proof[arm], flush=True)
    return contracts, proof, candidate["spec"]


def inputs():
    sel = read(DEST / "selection.json")
    assert sel["role"] == "validation" and sel["selected"] == sel["nominated"] == "activity"
    assert sel["n"] == 150405 and sel["total_wei"]["activity"] < min(
        sel["total_wei"]["base"], sel["total_wei"]["tcn"]
    )
    verify(sel["sha256"])
    audit = read(DEST / "audit_testing.json")
    assert digest(LOCK) == audit["freeze"] and read(LOCK)["winner"] == "q64x4"
    assert read(LOCK)["previous_lock_sha256"] == digest(OUTPUT / "selection.json")
    paths = [
        TAPE / "blocks.parquet",
        TAPE / "manifest.json",
        ASSETS / "manifest.json",
        DEST / "selection.json",
        PROTOCOL,
        VAL / "inputs.json",
        VAL / "evidence.npz",
        OUTPUT / "selection.json",
        LOCK,
        WINNER,
        OUTPUT / "combination_64_price.pkl",
        OUTPUT / "fit_64.pkl",
        OUTPUT / "fit_64.json",
        OUTPUT / "labels_64.npy",
        *(VAL / f"{a}.pt" for a in ARMS),
        *(VAL / f"{a}_train.npy" for a in BELL),
        *(ASSETS / f"ethereum-k{k}.pte" for k in PTE_SHA256),
    ]
    assert digest(ASSETS / "manifest.json") == MANIFEST_SHA256
    assert digest(OUTPUT / "fit_64.pkl") == audit["checkpoint"]
    for k, checksum in PTE_SHA256.items():
        assert digest(ASSETS / f"ethereum-k{k}.pte") == checksum
    hashes = sha(paths)
    verify({p: s for p, s in read(LOCK)["sha256"].items() if p in hashes})
    meta = read(VAL / "inputs.json")
    assert meta["protocol"] == digest(PROTOCOL)
    for a in BELL:
        name = f"{a}_train.npy"
        assert meta["sha256"][name] == digest(VAL / name)
    return hashes


def references():
    meta = read(TEST / "inputs.json")
    assert meta["protocol"] == digest(PROTOCOL)
    for arm in ARMS:
        assert meta[arm + "_sha256"] == digest(VAL / f"{arm}.pt")
    assert read(TEST / "check.json")["evidence"] == digest(TEST / "evidence.npz")
    for a in BELL:
        assert meta["sha256"][f"{a}.npy"] == digest(TEST / f"{a}.npy")
    return sha(
        [
            DEST / "cohort.csv",
            DEST / "audit_testing.json",
            TEST / "inputs.json",
            TEST / "check.json",
            TEST / "evidence.npz",
            *(TEST / f"{a}.npy" for a in BELL),
            DEST / "rolling_testing.npy",
            RESULTS / "decisions_testing.parquet",
            RESULTS / "replay_testing.json",
        ]
    )


def sources():
    base = HERE.parent
    files = [
        DOCS / "math_correction.md",
        DOCS / "protocollo_conferma_timing.md",
        ROOT / "uv.lock",
        ROOT / "pyproject.toml",
        ROOT / "MOBILE.yaml",
        ROOT / "app/src/rpc.ts",
        *sorted(HERE.glob("*.py")),
        HERE / "run.sh",
    ]
    for directory, names in [
        (ROOT / "src/kairos", "config corpus min_block_fee modeling temporal records"),
        (
            base,
            "paper_kairos_inference paper_ml_features paper_ml_paths paper_ml_prototypes "
            "paper_timing_cohort paper_timing_metrics paper_timing_ml paper_timing_policy "
            "stopping_metrics",
        ),
        (base / "predictive_error", "audit evaluate train"),
        (
            base / "distributional_bellman",
            "capacity combination research_data research_kernel sequential study tree",
        ),
        (base / "temporal_bellman", "encoders data kernel"),
        (base / "continuation_bellman", "backward"),
    ]:
        files += [directory / f"{name}.py" for name in names.split()]
    return sha(files)


def rebuild(expected=None):
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        contracts, proof, spec = kernels(folder)
        for arm in ARMS:
            path = OUT / f"{arm}.pkl.gz"
            if expected is not None:
                assert digest(folder / path.name) == expected[str(path.relative_to(ROOT))]
            if path.exists():
                assert digest(folder / path.name) == digest(path), path
            else:
                path.hardlink_to(folder / path.name)
    return contracts, proof, spec


def materialize():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    hashes = inputs()
    contracts, proof, spec = rebuild()
    hashes.update(sha([OUT / f"{arm}.pkl.gz" for arm in ARMS]))
    return dict(
        schema=1,
        frozen="2026-12-12",
        branch="math-dev",
        head="ac7e1a77ad48e427257387f2b83bf16fdac6783b",
        platform=platform.platform(),
        runtime=versions(),
        device="cpu",
        torch_threads=2,
        raw=dict(uuid=DATASET_ID, chain_id=1, export=read(TAPE / "manifest.json")["tool_version"]),
        parent_windows_inclusive=PAPER_WINDOWS,
        dry_run_utc_half_open=WINDOW,
        confirmation_utc_half_open=["2027-01-01", "2027-02-15"],
        primary="activity - kairos",
        units="wei/gas",
        timestamp="Unix seconds UTC",
        inference=dict(
            replicates=5000,
            seed=2026,
            paired_circular_utc_days=3,
            checks=[1, 7],
            quantiles=[0.025, 0.975],
        ),
        timing=dict(offsets=[1, 2, 3, 4, 5], tie="send (16 eps)", forced=5, tip=0, inclusion=1),
        codebook=dict(
            centers="fit_64.pkl:centers",
            donor_means="combination_64_price.pkl:means",
            prototypes=64,
            steps=4,
            fullness="2 * gas_used / gas_limit",
        ),
        static_float32=feature_names() + ["sin_60s", "cos_60s", "sin_300s", "cos_300s"],
        normalization="training loc/scale, clip +/-8 (MLP loc,scale and TCN stats[seq,static])",
        sequence_oldest_first=["fullness", "log1p_tx_count", "log1p_p50_wei", "log1p_p90_wei"],
        control="tcn: zero sequence columns 1:4 before normalization, static unchanged",
        tcn_checkpoints=contracts,
        mlp=read(OUTPUT / "fit_64.json"),
        kernel=dict(
            spec=spec,
            price_cuts_wei=CUTS,
            price_band="fixed at origin, searchsorted left",
            signals=["next", "mean of steps 2..4"],
            proof=proof,
            base="distributional_refinement/winner.pkl (q64x4)",
            tcn="timing_confirmation/tcn.pkl.gz",
            activity="timing_confirmation/activity.pkl.gz",
            rebuild="validation/{arm}_train.npy + training headers, no retraining",
        ),
        kairos=dict(
            **read(ASSETS / "manifest.json")["chains"]["ethereum"],
            policy="k=5,4,3,2 advance iff first argmax equals final class",
            seed="deterministic inference, no training seed attested by mobile assets",
        ),
        input_sha256=hashes,
        reference_only_sha256=references(),
        source_sha256=sources(),
    )


if __name__ == "__main__":
    result = materialize()
    if MANIFEST.exists():
        assert read(MANIFEST) == json.loads(json.dumps(result))
    else:
        with MANIFEST.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print("PASS", MANIFEST, digest(MANIFEST))
