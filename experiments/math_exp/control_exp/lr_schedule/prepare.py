"""Pin the split and verify both e018 restarts and the archived fixed trajectories."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..epoch_history import train as original
from ..epoch_history.data import get_blocks, get_training, training_rows
from ..epoch_history.evaluate import role_outcomes, score, verify_archive
from ..paper_ml_features import future_fullness
from ..paper_timing_cohort import paper_origins
from ..paper_timing_ml import digest
from ..temporal_bellman.kernel import fit
from . import donors

HERE = Path(__file__).parent
PLAN = json.loads((HERE / "protocol.json").read_text())
OLD = original.OUT
OUT = OLD.parent / "lr_schedule"
ROOT = original.ROOT
SEEDS = PLAN["seeds"]
EPOCHS = PLAN["checkpoints"]
N = original.FULL_N
STEPS = 578


def read(path):
    return json.loads(path.read_text())


def lock(path, record):
    if path.exists():
        if read(path) != record:
            raise ValueError(f"Different content at {path}")
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.rename(path)


def fixed(seed, e):
    return OLD / f"full/activity/s{seed}/e{e:03}.pt"


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def checked(path):
    assert digest(path) == read(OLD / "manifest.json")["sha256"][str(path.relative_to(ROOT))]
    return read(path)


def rows_for(blocks, split):
    lo, hi = PLAN[split]
    rows = np.arange(lo, hi + 1) - blocks.block_number.iloc[0]
    np.testing.assert_array_equal(blocks.block_number.to_numpy()[rows], np.arange(lo, hi + 1))
    return rows


def audit(seed):
    traj = checked(fixed(seed, 18).parent / "trajectory.json")
    c = traj["contract"]
    md = OLD / "data/full/manifest.json"
    assert c["data_manifest_sha256"] == digest(md)
    assert c["trainer_sha256"] == digest(Path(original.__file__))
    assert c["seed"] == seed and c["arch"] == "activity" and c["window"] == "full"
    assert c["schedule"] == "constant" and c["torch"] == torch.__version__ == "2.7.1"
    assert c["n"] == N == 1182065 and c["batch"] == original.BATCH == 2048
    assert c["learning_rate"] == .001 and c["weight_decay"] == .0001
    assert c["clip_sd"] == 8 and c["aux_mse_weight"] == .25
    assert c["device"] == "cpu" and c["cpu_threads"] == torch.get_num_threads() == 2
    base = load(fixed(seed, 18))
    rng = torch.Generator().manual_seed(seed)
    signatures = {}
    for epoch in range(1, 101):
        order = torch.randperm(N, generator=rng)
        row = traj["history"][epoch - 1]
        assert row["epoch"] == epoch and row["updates"] == epoch * STEPS
        assert row["epoch_complete"] and row["seen"] == N
        if epoch > 18:
            signatures[str(epoch)] = hashlib.sha256(order.numpy()).hexdigest()
        if epoch in EPOCHS:
            path = fixed(seed, epoch)
            assert digest(path) == traj["checkpoints"][path.stem]
            st = load(path)
            assert st["config"] == original.TCN and st["contract"] == c
            assert st["epoch"] == epoch and st["updates"] == epoch * STEPS
            assert st["history"] == traj["history"][:epoch]
            assert torch.equal(st["shuffle"], rng.get_state())
            assert torch.equal(st["torch_rng"], base["torch_rng"])
            torch.testing.assert_close(st["stats"], base["stats"], rtol=0, atol=0)
            opt = st["optimizer"]
            assert opt["param_groups"] == base["optimizer"]["param_groups"]
            g, = opt["param_groups"]
            assert g["lr"] == .001 and g["weight_decay"] == .0001
            assert len(opt["state"]) == len(st["model"])
            assert all(int(v["step"]) == epoch * STEPS for v in opt["state"].values())
    if seed == 2026:
        path = original.FROZEN / "activity.pt"
        assert digest(path) == read(original.FROZEN / "inputs.json")["activity_sha256"]
        ref = load(path)
        assert ref["contract"]["inputs"] == checked(md)["contract_inputs"]
        for key in ["stats", "optimizer", "model", "shuffle"]:
            torch.testing.assert_close(base[key], ref[key], rtol=0, atol=0)
    return dict(order_sha256=signatures, fixed_sha256={
        str(e): digest(fixed(seed, e)) for e in EPOCHS})


def prepare():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    old = digest(OLD / "manifest.json")
    contract = dict(protocol=digest(HERE / "protocol.json"), archive=old,
                    donors=digest(HERE / "donors.py"), prepare=digest(Path(__file__)))
    lock(OUT / "plan.json", dict(plan=PLAN, contract=contract))
    if (OUT / "audit.json").exists():
        assert read(OUT / "audit.json")["contract"] == contract
        return
    audit_log = {str(seed): audit(seed) for seed in SEEDS}
    print("Fixed trajectory RNG and Adam verified", flush=True)
    for left, right in zip(["train", "guide", "selection"], ["guide", "selection", "replay"]):
        end, start = PLAN[left][-1], PLAN[right][0]
        assert start - end - 1 == PLAN["purge"] and end + 5 < start - 19
    data = get_training("full")
    blocks = get_blocks("validation")
    tr = training_rows(blocks, "full")
    np.testing.assert_array_equal(tr, rows_for(blocks, "train"))
    val = paper_origins(blocks, "validation")
    guide = rows_for(blocks, "guide")
    select = rows_for(blocks, "selection")
    assert val[0] == guide[0] and val[-1] == select[-1]
    ref = role_outcomes(blocks, val, "validation")
    for seed in SEEDS:
        path = fixed(seed, 18)
        tx = original.prediction_signals(blocks, np.arange(tr[0], tr[-1]+2), path, data["means"])
        model = fit(blocks, tr, tx, n1=64)
        vx = original.prediction_signals(blocks, np.arange(val[0], val[-1]+4), path, data["means"])
        result, forecast, metrics, _ = score(blocks, val, vx, model, ref, None)
        prev = path.parent / "e018_validation"
        meta = checked(prev / "manifest.json")
        assert digest(prev / "decisions.parquet") == meta["files"]["decisions.parquet"]
        import pandas as pd
        pd.testing.assert_frame_equal(result, pd.read_parquet(prev / "decisions.parquet"), check_exact=True)
        proof = dict(total_wei=metrics["total_wei"], identical_archive_rows=len(result))
        if seed == 2026:
            proof.update(verify_archive("validation", "activity", result, forecast))
            assert proof["archive_different_offsets"] == proof["archive_different_cells"] == 0
            assert proof["archive_max_abs_crps"] < 1e-12
        audit_log[str(seed)]["baseline"] = proof
        print(seed, proof, flush=True)
    for name, array in [("D", donors.distances(data)),
                        ("guide", donors.observed(data, future_fullness(blocks, guide)))]:
        np.save(OUT / f"{name}.npy", array)
    cache = {f.name: digest(f) for f in (OUT / "D.npy", OUT / "guide.npy")}
    lock(OUT / "audit.json", dict(contract=contract, seeds=audit_log, cache=cache,
                                 n_guide=len(guide), n_selection=len(select)))
    print("Ready", len(guide), len(select), flush=True)


if __name__ == "__main__":
    prepare()
