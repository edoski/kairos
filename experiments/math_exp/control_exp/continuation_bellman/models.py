"""Squared-error continuation regressors fitted only on the prefix supplied by backward.py."""

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_SETTINGS = {
    "ridge": {"alpha": 1e-4},
    "boost": {
        "loss": "squared_error",
        "max_iter": 48,
        "max_leaf_nodes": 15,
        "learning_rate": 0.10,
        "max_bins": 63,
        "min_samples_leaf": 100,
        "l2_regularization": 2.0,
        "early_stopping": False,
    },
    "mlp": {
        "hidden": (64, 32),
        "epochs": 12,
        "batch": 4096,
        "lr": 0.001,
        "weight_decay": 1e-4,
        "clip_sd": 8.0,
        "threads": 4,
    },
}
MODEL_SETTINGS["mlp_aux"] = {**MODEL_SETTINGS["mlp"], "aux_weight": 0.25}


def _batches(n, size=8192):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


@dataclass
class LinearHead:
    coefficients: np.ndarray
    intercept: float

    def predict(self, x):
        out = np.empty(len(x))
        for part in _batches(len(x)):
            out[part] = x[part] @ self.coefficients + self.intercept
        return out


def _ridge(x, y, w):
    # Accumulate in doubles with bounded auxiliary memory. Standardizing predictors
    # makes the penalty independent of units; the intercept is never penalized.
    loc = np.zeros(x.shape[1])
    center = np.average(y, weights=w)
    for part in _batches(len(x)):
        loc += w[part] @ x[part]
    loc /= w.sum()
    gram = np.zeros((len(loc), len(loc)))
    rhs = np.zeros_like(loc)
    for part in _batches(len(x)):
        features = x[part] - loc
        weighted = features * w[part, None]
        gram += features.T @ weighted
        rhs += weighted.T @ (y[part] - center)
    scale = np.sqrt(np.diag(gram) / w.sum())
    scale[scale == 0] = 1.0
    standardized = gram / np.outer(scale, scale)
    standardized.flat[:: len(scale) + 1] += MODEL_SETTINGS["ridge"]["alpha"] * w.sum()
    coefficients = np.linalg.solve(standardized, rhs / scale) / scale
    return LinearHead(coefficients, float(center - loc @ coefficients))


@dataclass
class BoostHead:
    baseline: float
    trees: tuple

    def predict(self, x):
        out = np.full(len(x), self.baseline, dtype=np.float64)
        for part in _batches(len(x), 32768):
            values = x[part]
            rows = np.arange(len(values))
            for feat, threshold, left, right, value in self.trees:
                node = np.zeros(len(rows), dtype=np.intp)
                # Leaves point to themselves; all traversals finish at maximum depth.
                while True:
                    child = np.where(
                        values[rows, feat[node]] <= threshold[node], left[node], right[node]
                    )
                    if np.array_equal(node, child):
                        break
                    node = child
                out[part] += value[node]
        return out


def _boost_worker(path, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    x = np.load(path / "x.npy", mmap_mode="r")
    y = np.load(path / "y.npy", mmap_mode="r")
    w = np.load(path / "w.npy", mmap_mode="r")
    estimator = HistGradientBoostingRegressor(**MODEL_SETTINGS["boost"], random_state=seed)
    with threadpool_limits(limits=4):
        estimator.fit(x, y, sample_weight=w)
        take = np.linspace(0, len(x) - 1, min(4096, len(x)), dtype=int)
        reference = estimator.predict(x[take])
    trees = []
    for (tree,) in estimator._predictors:
        nodes = tree.nodes
        leaf = nodes["is_leaf"].astype(bool)
        index = np.arange(len(nodes), dtype=int)
        trees.append(
            (
                nodes["feature_idx"].astype(int),
                nodes["num_threshold"].copy(),
                np.where(leaf, index, nodes["left"]),
                np.where(leaf, index, nodes["right"]),
                nodes["value"].copy(),
            )
        )
    baseline = float(estimator._baseline_prediction.item())
    np.testing.assert_allclose(
        BoostHead(baseline, trees).predict(x[take]), reference, rtol=1e-12, atol=1e-12
    )
    np.savez(
        path / "trees.npz",
        baseline=baseline,
        **{f"tree{i}_{j}": arr for i, tree in enumerate(trees) for j, arr in enumerate(tree)},
    )


def _boost(x, y, w, seed):
    from importlib.util import find_spec

    from ..inclusion_boosting import _external_python

    python = sys.executable if find_spec("sklearn") else _external_python()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for name, val in (("x", x), ("y", y), ("w", w)):
            np.save(path / f"{name}.npy", val)
        subprocess.run(
            [python, __file__, tmp, str(seed)],
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "4", "LOKY_MAX_CPU_COUNT": "4"},
        )
        with np.load(path / "trees.npz") as saved:
            trees = tuple(
                tuple(saved[f"tree{i}_{j}"] for j in range(5))
                for i in range(MODEL_SETTINGS["boost"]["max_iter"])
            )
            return BoostHead(float(saved["baseline"]), trees)


@dataclass
class NeuralHead:
    model: object
    center: np.ndarray
    scale: np.ndarray
    target_center: float
    target_scale: float

    def predict(self, x):
        import torch

        # Match the CPU kernel configuration used when scoring the selected checkpoint.
        threads = MODEL_SETTINGS["mlp"]["threads"]
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
        out = np.empty(len(x))
        with torch.inference_mode():
            for part in _batches(len(x)):
                features = (x[part] - self.center) / self.scale
                np.clip(
                    features,
                    -MODEL_SETTINGS["mlp"]["clip_sd"],
                    MODEL_SETTINGS["mlp"]["clip_sd"],
                    out=features,
                )
                z = self.model(torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)))[
                    :, 0
                ]
                out[part] = z.numpy().astype(np.float64) * self.target_scale + self.target_center
        return out


def _network(x, y, w, seed, aux):
    import torch
    from torch import nn

    cfg = MODEL_SETTINGS["mlp_aux" if aux is not None else "mlp"]
    torch.set_num_threads(cfg["threads"])
    # Input matrix owned by this fit. Scalers see only its training prefix.
    features = torch.from_numpy(np.array(x, order="C", dtype=np.float32, copy=True))
    scale, loc = torch.std_mean(features, dim=0, correction=0)
    scale = torch.where(scale > 0, scale, 1.0)
    features.sub_(loc).div_(scale).clamp_(-cfg["clip_sd"], cfg["clip_sd"])
    targets = y[:, None] if aux is None else np.column_stack((y, aux))
    mu = np.average(targets, axis=0, weights=w)
    sd = np.sqrt(np.average((targets - mu) ** 2, axis=0, weights=w))
    sd[sd == 0] = 1.0
    targets = torch.from_numpy(((targets - mu) / sd).astype(np.float32))
    weight = torch.from_numpy(w.astype(np.float32))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        h1, h2 = cfg["hidden"]
        model = nn.Sequential(
            nn.Linear(x.shape[1], h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, targets.shape[1]),
        )
    order = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    for _ in range(cfg["epochs"]):
        for ids in torch.randperm(len(x), generator=order).split(cfg["batch"]):
            errors = (model(features[ids]) - targets[ids]).square()
            loss = errors[:, 0]
            if aux is not None:
                loss = loss + cfg["aux_weight"] * errors[:, 1]
            optimizer.zero_grad(set_to_none=True)
            (weight[ids] * loss).mean().backward()
            optimizer.step()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError("Nonfinite neural parameters")
    return NeuralHead(model.eval(), loc.numpy(), scale.numpy(), float(mu[0]), float(sd[0]))


@dataclass(frozen=True)
class HeadFactory:
    name: str
    seed: int

    @property
    def multitask(self):
        return self.name == "mlp_aux"

    def __call__(self, x, y, weight_or_none, horizon, aux_y=None):
        x = np.asarray(x)
        y = np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or y.shape != (len(x),) or not len(x) or not np.isfinite(y).all():
            raise ValueError("Training needs a nonempty finite target for each row")
        if not all(np.isfinite(x[part]).all() for part in _batches(len(x))):
            raise ValueError("Nonfinite training inputs")
        w = (
            np.ones(len(x))
            if weight_or_none is None
            else np.asarray(weight_or_none, dtype=np.float64)
        )
        if w.shape != y.shape or not np.isfinite(w).all() or w.min() < 0 or w.sum() <= 0:
            raise ValueError("Weights must be finite, nonnegative and have positive mass")
        w = w / w.mean()
        if self.name == "ridge":
            return _ridge(x, y, w)
        if self.name == "boost":
            return _boost(x, y, w, self.seed + horizon)
        if aux_y is not None:
            aux_y = np.asarray(aux_y, dtype=np.float64)
            if not self.multitask or aux_y.shape != y.shape or not np.isfinite(aux_y).all():
                raise ValueError("Invalid auxiliary target")
        return _network(x, y, w, self.seed + horizon, aux_y)


def make_head(name, seed=2026):
    if name not in MODEL_SETTINGS:
        raise ValueError(f"Unknown continuation regressor {name}")
    return HeadFactory(name, seed)


if __name__ == "__main__":
    _boost_worker(Path(sys.argv[1]), int(sys.argv[2]))
