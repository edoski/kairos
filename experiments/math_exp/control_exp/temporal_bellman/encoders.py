"""Finite causal temporal encoders for a mixture of 64 empirical joint trajectories."""

import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..paper_ml_prototypes import CFG

PATCH = 4
CLASSES = 64
PAIR_I, PAIR_J = np.triu_indices(4, k=1)


class CausalResidual(nn.Module):
    """Two-tap causal convolution with explicit left padding on the time dimension."""

    def __init__(self, width, dilation):
        super().__init__()
        self.dilation = dilation
        self.current = nn.Linear(width, width)
        self.delayed = nn.Linear(width, width, bias=False)

    def forward(self, x, last=False):
        if last:
            return x[:, -1] + F.relu(
                self.current(x[:, -1]) + self.delayed(x[:, -1 - self.dilation])
            )
        old = F.pad(self.delayed(x[:, : -self.dilation]), (0, 0, self.dilation, 0))
        return x + F.relu(self.current(x) + old)


class TemporalEncoder(nn.Module):
    def __init__(self, arch, lag, channels, static_dim):
        super().__init__()
        self.arch = arch
        self.lag = lag
        n_tokens = math.ceil(lag / PATCH)
        if lag < PATCH + 1:
            raise ValueError("A temporal encoder requires at least two patches")
        if arch == "tcn":
            width = 23
            self.input = nn.Linear(PATCH * channels, width)
            self.residual = nn.ModuleList(
                CausalResidual(width, 2**k) for k in range(math.ceil(math.log2(n_tokens)))
            )
        elif arch == "gru":
            width = 22
            self.gru = nn.GRU(PATCH * channels, width, batch_first=True)
        else:
            raise ValueError(f"Unknown architecture {arch}")
        self.head = nn.Sequential(
            nn.Linear(width + static_dim, 96),
            nn.ReLU(),
            nn.Linear(96, 64),
            nn.ReLU(),
            nn.Linear(64, CLASSES + 4),
        )

    def forward(self, history, static):
        if history.shape[1] != self.lag:
            raise ValueError("Unexpected history length")
        if self.lag % PATCH:
            history = F.pad(history, (0, 0, PATCH - self.lag % PATCH, 0))
        tokens = history.reshape(len(history), history.shape[1] // PATCH, -1)
        if self.arch == "gru":
            _, hidden = self.gru(tokens)
            last = hidden[0]
        else:
            encoded = self.input(tokens)
            for i, block in enumerate(self.residual):
                encoded = block(encoded, last=i == len(self.residual) - 1)
            last = encoded
        return self.head(torch.cat((last, static), dim=1))


def observed_variograms(targets):
    return np.sqrt(np.abs(targets[:, PAIR_I] - targets[:, PAIR_J]))


def donor_variograms(targets, labels):
    """Empirical donor moments, in the order (01,02,03,12,13,23)."""
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=CLASSES)
    if len(counts) != CLASSES or np.any(counts == 0):
        raise ValueError("The training prefix must support every prototype")
    v = observed_variograms(targets)
    return np.column_stack([np.bincount(labels, weights=h) / counts for h in v.T]).astype("f4")


def device_name():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _positions(sequence, static, rows, lag):
    rows = np.asarray(rows)
    if (
        sequence.ndim != 2
        or static.ndim != 2
        or len(sequence) != len(static)
        or rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or not len(rows)
        or rows.min() < lag - 1
        or rows.max() >= len(sequence)
    ):
        raise ValueError("Unaligned block features or invalid parent positions")
    return rows.astype(np.int64, copy=False)


def _values(sequence, static, rows, lag):
    lo, hi = int(rows.min()), int(rows.max()) + 1
    # Consume only the required feature prefix, even if the caller has a longer archive.
    past = torch.from_numpy(np.ascontiguousarray(sequence[lo - lag + 1 : hi], dtype=np.float32))
    now = torch.from_numpy(np.ascontiguousarray(static[lo:hi], dtype=np.float32))
    if not torch.isfinite(past).all() or not torch.isfinite(now).all():
        raise ValueError("Nonfinite block features")
    return past, now, torch.from_numpy(rows - lo)


def _stats(x):
    sd, loc = torch.std_mean(x, dim=0, correction=0)
    return loc, torch.where(sd > 0, sd, 1)


def _standardize(values, stats, lag, device):
    past, now, indices = values
    for loc, scale in stats:
        if (
            not torch.isfinite(loc).all()
            or not torch.isfinite(scale).all()
            or not (scale > 0).all()
        ):
            raise ValueError("Invalid training normalizer")
    past = ((past - stats[0][0]) / stats[0][1]).clamp_(-CFG["clip_sd"], CFG["clip_sd"]).to(device)
    now = ((now - stats[1][0]) / stats[1][1]).clamp_(-CFG["clip_sd"], CFG["clip_sd"]).to(device)
    return past.unfold(0, lag, 1).transpose(1, 2), now, indices.to(device)


def _digest(*arrays):
    checksum = hashlib.sha256()
    for a in arrays:
        arr = np.ascontiguousarray(a)
        checksum.update(str((arr.dtype.str, arr.shape)).encode())
        checksum.update(memoryview(arr).cast("B"))
    return checksum.hexdigest()


def fit_encoder(
    sequence,
    static,
    rows,
    targets,
    labels,
    donor_variogram,
    checkpoint,
    *,
    arch,
    loss,
    lag=20,
    epochs=18,
    batch=2048,
    seed=2026,
    device=None,
):
    """Fit contiguous training parents and atomically checkpoint every full pass."""
    if loss not in ("original", "joint") or min(epochs, batch) < 1:
        raise ValueError("Invalid loss or fit budget")
    rows = _positions(sequence, static, rows, lag)
    if np.any(np.diff(rows) != 1):
        raise ValueError("Encoder fit expects a contiguous training prefix")
    targets = np.asarray(targets, dtype="f4")
    labels = np.asarray(labels)
    donor_variogram = np.asarray(donor_variogram, dtype="f4")
    if (
        targets.shape != (len(rows), 4)
        or labels.shape != rows.shape
        or labels.dtype.kind not in "iu"
        or not np.all((targets >= 0) & (targets <= 2))
        or not np.all((labels >= 0) & (labels < CLASSES))
        or donor_variogram.shape != (CLASSES, 6)
        or not np.isfinite(donor_variogram).all()
    ):
        raise ValueError("Invalid prototype training targets")
    device = device or device_name()
    values = _values(sequence, static, rows, lag)
    config = dict(arch=arch, lag=lag, channels=sequence.shape[1], static_dim=static.shape[1])
    contract = dict(
        config=config,
        loss=loss,
        batch=batch,
        seed=seed,
        rows=[int(rows[0]), int(rows[-1])],
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        objective_settings={
            k: CFG[k] for k in ("learning_rate", "weight_decay", "aux_mse_weight", "clip_sd")
        },
        inputs=_digest(values[0].numpy(), values[1].numpy(), targets, labels, donor_variogram),
        torch=str(torch.__version__),
        device=device,
    )
    path = Path(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else None
    if state is not None and (state["contract"] != contract or state["epoch"] > epochs):
        raise ValueError(f"Checkpoint does not match this fit: {path}")
    if state is not None and state["epoch"] == epochs:
        return state["history"]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = TemporalEncoder(**config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CFG["learning_rate"], weight_decay=CFG["weight_decay"]
    )
    history = []
    stats = [_stats(x) for x in values[:2]] if state is None else state["stats"]
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["shuffle"])
        history = state["history"]
    past, now, _ = _standardize(values, stats, lag, device)
    del values
    y = torch.from_numpy(targets).to(device)
    groups = torch.from_numpy(labels.astype("i8")).to(device)
    if loss == "joint":
        observed = torch.from_numpy(observed_variograms(targets)).to(device)
        moments = torch.from_numpy(donor_variogram).to(device)
    for epoch in range(len(history), epochs):
        start = time.monotonic()
        aggregate = torch.zeros((), device=device)
        for idx in torch.randperm(len(rows), generator=generator).split(batch):
            idx = idx.to(device)
            logits, aux = model(past[idx], now[idx]).split((CLASSES, 4), dim=1)
            objective = F.cross_entropy(logits, groups[idx]) + CFG["aux_mse_weight"] * F.mse_loss(
                2 * aux.sigmoid(), y[idx]
            )
            if loss == "joint":
                objective = objective + 0.25 * F.mse_loss(
                    logits.softmax(1) @ moments, observed[idx]
                )
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
            aggregate += objective.detach() * len(idx)
        mean = float(aggregate.item() / len(rows))
        if not math.isfinite(mean) or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ArithmeticError("Nonfinite fit")
        history.append(dict(epoch=epoch + 1, loss=mean, seconds=time.monotonic() - start))
        state = dict(
            config=config,
            contract=contract,
            epoch=epoch + 1,
            history=history,
            stats=stats,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            shuffle=generator.get_state(),
        )
        partial = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, partial)
        partial.replace(path)
        print(
            f"{path.stem} epoch={epoch + 1}/{epochs} loss={mean:.5f} "
            f"s={history[-1]['seconds']:.1f}",
            flush=True,
        )
    return history


def predict_encoder(sequence, static, rows, checkpoint, *, batch=4096, device=None):
    """Return conditional weights of the 64 joint donor laws at each requested parent."""
    device = device or device_name()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = state["config"]
    rows = _positions(sequence, static, rows, cfg["lag"])
    model = TemporalEncoder(**cfg)
    model.load_state_dict(state["model"])
    model.eval().to(device)
    values = _values(sequence, static, rows, cfg["lag"])
    past, now, indices = _standardize(values, state["stats"], cfg["lag"], device)
    del values
    result = np.empty((len(rows), CLASSES), dtype="f4")
    with torch.inference_mode():
        for start in range(0, len(rows), batch):
            part = slice(start, start + batch)
            idx = indices[part]
            result[part] = model(past[idx], now[idx])[:, :CLASSES].softmax(1).cpu().numpy()
    if not np.allclose(result.sum(axis=1), 1, rtol=0, atol=1e-6):
        raise ArithmeticError("Invalid predictive distribution")
    return result
