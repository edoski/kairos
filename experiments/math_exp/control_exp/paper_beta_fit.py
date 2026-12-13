"""Regressione Beta della fase 7.2 per la fullness, con masse empiriche ai due estremi."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, digamma


@dataclass(frozen=True)
class BetaFit:
    center: tuple[float, float]
    scale: tuple[float, float]
    alpha_coef: tuple[float, float, float]
    beta_coef: tuple[float, float, float]
    p_empty: float
    p_full: float

    def shapes(self, share, base_wei):
        """Forme Beta per share in [0,1] e base fee del parent in wei/gas."""
        r = (np.asarray(share) - self.center[0]) / self.scale[0]
        b = (np.log(np.asarray(base_wei) / 1e9) - self.center[1]) / self.scale[1]
        alpha = np.exp(self.alpha_coef[0] + self.alpha_coef[1] * r + self.alpha_coef[2] * b)
        beta = np.exp(self.beta_coef[0] + self.beta_coef[1] * r + self.beta_coef[2] * b)
        return alpha, beta

    def mean_fullness(self, share, base_wei):
        """Media analitica della miscela, nella scala di fullness [0,2]."""
        alpha, beta = self.shapes(share, base_wei)
        return 2 * (self.p_full + (1 - self.p_empty - self.p_full) * (alpha / (alpha + beta)))


def _fit_transitions(share, base, target):
    share, base, target = (np.asarray(v, dtype=float) for v in (share, base, target))
    if (
        target.ndim != 1
        or share.shape != target.shape
        or base.shape != target.shape
        or not np.all((share >= 0) & (share <= 1) & (target >= 0) & (target <= 1))
        or not np.all(np.isfinite(base) & (base > 0))
    ):
        raise ValueError("Transizioni non valide per il fit Beta")
    raw = np.column_stack([share, np.log(base / 1e9)])
    inside = (target > 0) & (target < 1)
    if inside.sum() < 6 or np.any(raw.std(axis=0) == 0):
        raise ValueError("Training insufficiente o regressori costanti")
    center, scale = raw.mean(axis=0), raw.std(axis=0)
    design = np.column_stack([np.ones(inside.sum()), (raw[inside] - center) / scale])
    log_y, log_one_minus_y = np.log(target[inside]), np.log1p(-target[inside])
    fits = {}
    for name in ("unconditional", "conditional"):
        # Con la sola intercetta i due logaritmi medi sono statistiche sufficienti.
        if name == "unconditional":
            x = np.ones((1, 1))
            ly, l1y = np.array([log_y.mean()]), np.array([log_one_minus_y.mean()])
        else:
            x, ly, l1y = design, log_y, log_one_minus_y

        def loss(theta, x=x, ly=ly, l1y=l1y):
            width = x.shape[1]
            alpha = np.exp(x @ theta[:width])
            beta = np.exp(x @ theta[width:])
            value = np.mean(betaln(alpha, beta) - (alpha - 1) * ly - (beta - 1) * l1y)
            common = digamma(alpha + beta)
            grad_a = x.T @ ((digamma(alpha) - common - ly) * alpha) / len(x)
            grad_b = x.T @ ((digamma(beta) - common - l1y) * beta) / len(x)
            return value, np.r_[grad_a, grad_b]

        width = x.shape[1]
        fit = minimize(
            loss,
            np.zeros(2 * width),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-5, 5)] * (2 * width),
            options={"ftol": 1e-12, "gtol": 1e-8},
        )
        if not fit.success or not np.isfinite(fit.fun):
            raise ArithmeticError(f"Stima Beta {name} fallita: {fit.message}")
        a, b = np.pad(fit.x.reshape(2, width), ((0, 0), (0, 3 - width)))
        fits[name] = BetaFit(
            tuple(center),
            tuple(scale),
            tuple(a),
            tuple(b),
            np.mean(target == 0),
            np.mean(target == 1),
        )
    return fits


def fit_beta_policies(blocks, train):
    """Stima sui parent contigui di training e le loro fullness osservate in h+1."""
    train = np.asarray(train)
    if (
        train.ndim != 1
        or train.dtype.kind not in "iu"
        or not len(train)
        or train[0] < 0
        or train[-1] + 1 >= len(blocks)
        or np.any(np.diff(train) != 1)
    ):
        raise ValueError("Servono parent di training consecutivi con figlio osservato")
    history = blocks.iloc[train[0] : train[-1] + 2]
    if not history.block_number.diff().iloc[1:].eq(1).all():
        raise ValueError("Manca un blocco nella sequenza di training")
    share = (history.gas_used / history.gas_limit).to_numpy()
    return _fit_transitions(share[:-1], history.base_fee_per_gas.to_numpy()[:-1], share[1:])


def check_beta_pilot(root):
    """Riconcilia MLE e medie in validation con i parametri storici salvati dalla 7.2."""
    pilot = root / "outputs/control_exp/mempool_pilot/2026-07-19"
    observations = pd.read_csv(pilot / "phase7_1/transitions.csv")
    archived = json.loads((pilot / "phase7_2/model_parameters.json").read_text())
    train = observations.loc[observations.role.eq("train")]
    valid = observations.loc[observations.role.eq("validation")]
    fitted = _fit_transitions(train.x / 2, train.base_wei, train.target_x / 2)["conditional"]
    old = BetaFit(
        tuple(archived["scalers"]["False"]["mean"]),
        tuple(archived["scalers"]["False"]["scale"]),
        tuple(archived["beta"]["alpha_coef"]),
        tuple(archived["beta"]["beta_coef"]),
        archived["p0"],
        archived["p1"],
    )
    coef_error = np.max(
        np.abs(np.r_[fitted.alpha_coef, fitted.beta_coef] - np.r_[old.alpha_coef, old.beta_coef])
    )
    args = (valid.x / 2, valid.base_wei)
    mean_error = np.max(np.abs(fitted.mean_fullness(*args) - old.mean_fullness(*args)))
    if (
        len(train) != archived["training_rows"]
        or len(valid) != archived["validation_rows"]
        or not np.allclose((fitted.center, fitted.scale), (old.center, old.scale))
        or (fitted.p_empty, fitted.p_full) != (old.p_empty, old.p_full)
        or max(coef_error, mean_error) > 5e-5
    ):
        raise ArithmeticError("Il fit Beta non riproduce il pilota storico")
    return dict(
        n_train=len(train),
        n_valid=len(valid),
        max_abs_coef_error=coef_error,
        max_abs_mean_error=mean_error,
    )
