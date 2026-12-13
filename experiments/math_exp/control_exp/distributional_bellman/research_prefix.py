"""Refit the complete 64-prototype encoder on an expanding-window training prefix."""

import json
import os
import pickle
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..inclusion_boosting import _external_python
from ..paper_ml_features import future_fullness
from ..paper_ml_prototypes import CFG, inputs
from ..paper_timing_cohort import paper_origins
from .capacity import OUTPUT, peak_rss_bytes

DEST = OUTPUT.parent / "distributional_refinement"


def internal_rows(blocks):
    train = paper_origins(blocks, "training")
    split = len(train) * 3 // 4
    return train[:split], train[split + 200 :]


def main():
    from .research_data import development_blocks, features

    if (DEST / "selection.json").exists():
        raise FileExistsError("Prefix encoder is part of the frozen refinement")
    DEST.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    started = time.monotonic()
    blocks = development_blocks()
    train, hold = internal_rows(blocks)
    assert train[-1] + 5 < hold[0] - 20
    y = future_fullness(blocks, train)
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        np.save(work / "y.npy", y.astype(np.float32))
        subprocess.run(
            [_external_python(), "-m", __package__ + ".capacity", "cluster", "64", "--work", name],
            env={**os.environ, "LOKY_MAX_CPU_COUNT": "2"},
            check=True,
        )
        sklearn_version = (work / "sklearn.txt").read_text().strip()
        labels = np.load(work / "labels.npy")
        centers = np.load(work / "centers.npy")
    means = np.stack([y[labels == j].mean(axis=0) for j in range(64)])
    x = torch.empty((len(train), inputs(blocks, train[:1]).shape[1]))
    for i in range(0, len(x), 16384):
        sl = slice(i, i + 16384)
        x[sl] = torch.from_numpy(inputs(blocks, train[sl]))
    scale, loc = torch.std_mean(x, dim=0, correction=0)
    scale = torch.where(scale > 0, scale, 1)
    x.sub_(loc).div_(scale).clamp_(-CFG["clip_sd"], CFG["clip_sd"])
    target = torch.tensor(y, dtype=torch.float32)
    group = torch.tensor(labels, dtype=torch.long)
    torch.manual_seed(CFG["seed"])
    order = torch.Generator().manual_seed(CFG["seed"])
    a, b = CFG["hidden"]
    model = nn.Sequential(
        nn.Linear(x.shape[1], a), nn.ReLU(), nn.Linear(a, b), nn.ReLU(), nn.Linear(b, 68)
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=CFG["learning_rate"], weight_decay=CFG["weight_decay"]
    )
    for epoch in range(CFG["epochs"]):
        for ids in torch.randperm(len(x), generator=order).split(CFG["batch"]):
            logits, aux = model(x[ids]).split((64, 4), dim=1)
            loss = F.cross_entropy(logits, group[ids]) + CFG["aux_mse_weight"] * F.mse_loss(
                2 * aux.sigmoid(), target[ids]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        print(f"Prefix epoch {epoch + 1}/{CFG['epochs']}", flush=True)
    del x, target, group, opt
    fit = dict(centers=centers, model=model.eval(), loc=loc, scale=scale, library={"means": means})
    with (DEST / "prefix_encoder.pkl").open("wb") as stream:
        pickle.dump(fit, stream, protocol=5)
    for name, rows, extra in (("train", train, 1), ("hold", hold, 3)):
        np.save(
            DEST / f"prefix_{name}.npy",
            features(blocks, np.arange(rows[0], rows[-1] + 1 + extra), fit),
        )
    (DEST / "prefix.json").write_text(
        json.dumps(
            dict(
                fit_n=len(train),
                hold_n=len(hold),
                fit_last_height=int(blocks.block_number.iloc[train[-1]]),
                hold_first_height=int(blocks.block_number.iloc[hold[0]]),
                epochs=CFG["epochs"],
                sklearn=sklearn_version,
                seed=CFG["seed"],
                peak_rss_bytes=peak_rss_bytes(),
                seconds=time.monotonic() - started,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
