"""Parità con il fit Beta nativo della 7.2 e confini temporali del training."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.stats import beta

from experiments.math_exp.control_exp.paper_beta_fit import fit_beta_policies


def _sample():
    rng = np.random.default_rng(42)
    gas = np.rint(6_000_000 * rng.beta(2, 3, 903)).astype(int)
    gas[10], gas[20] = 0, 6_000_000
    blocks = pd.DataFrame(
        {
            "block_number": np.arange(len(gas)) + 100,
            "gas_used": gas,
            "gas_limit": 6_000_000,
            "base_fee_per_gas": np.rint(1e9 * rng.lognormal(size=len(gas))).astype(int),
        }
    )
    return blocks, np.arange(2, 900)


def test_native_beta_mle_and_endpoint_mixture():
    blocks, train = _sample()
    fits = fit_beta_policies(blocks, train)
    fit = fits["conditional"]
    share = (blocks.gas_used / blocks.gas_limit).to_numpy()
    base = blocks.base_fee_per_gas.to_numpy()
    raw = np.column_stack((share[train], np.log(base[train] / 1e9)))
    target = share[train + 1]
    inside = (target > 0) & (target < 1)
    x = np.column_stack((np.ones(len(train)), (raw - raw.mean(0)) / raw.std(0)))
    x = x[inside]

    def native_loss(theta):
        alpha, beta_shape = np.exp(x @ theta[:3]), np.exp(x @ theta[3:])
        return -beta.logpdf(target[inside], alpha, beta_shape).mean()

    native = minimize(
        native_loss,
        np.zeros(6),
        method="L-BFGS-B",
        bounds=[(-5, 5)] * 6,
        options={"ftol": 1e-12, "gtol": 1e-8},
    )
    assert native.success
    np.testing.assert_allclose(np.r_[fit.alpha_coef, fit.beta_coef], native.x, atol=3e-5, rtol=0)
    assert fit.p_empty == fit.p_full == 1 / len(train)
    null = fits["unconditional"]
    alpha, beta_shape, _, _ = beta.fit(target[inside], floc=0, fscale=1)
    aa, bb = null.shapes(share[train], base[train])
    np.testing.assert_allclose(aa, alpha, rtol=1e-6)
    np.testing.assert_allclose(bb, beta_shape, rtol=1e-6)
    expected = 2 * (null.p_full + (1 - null.p_full - null.p_empty) * aa / (aa + bb))
    np.testing.assert_allclose(null.mean_fullness(share[train], base[train]), expected)


def test_fit_uses_only_training_parents_and_their_children():
    blocks, train = _sample()
    fits = fit_beta_policies(blocks, train)
    blocks.loc[train[-1] + 2 :, ["base_fee_per_gas", "gas_used"]] = 0
    assert fit_beta_policies(blocks, train) == fits
    with pytest.raises(ValueError, match="consecutivi"):
        fit_beta_policies(blocks, train[::2])
    blocks.loc[train[-1] + 1, "block_number"] += 1
    with pytest.raises(ValueError, match="Manca un blocco"):
        fit_beta_policies(blocks, train)
