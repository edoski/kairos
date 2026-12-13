"""Fase 7.6.5: distribuzione della fullness e dipendenza residua su blocchi consecutivi."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import correlate
from scipy.special import digamma, expit, gammaln, logit
from scipy.stats import norm, t

LAGS = (1, 5, 10, 20, 50, 100, 200)


def daily_blocks(frame, day):
    """Lag 1 = parent h, lag 200 = h-199. Target e storie interamente nella data UTC."""
    start = int(pd.Timestamp(day, tz="UTC").timestamp())
    if not frame.timestamp.between(start, start + 86400 - 1).all():
        raise ValueError("Blocchi fuori giornata")
    f = frame.loc[frame.timestamp + 4 < start + 86400].copy()
    if (
        not f.block_number.diff().iloc[1:].eq(1).all()
        or not f.timestamp.diff().iloc[1:].gt(0).all()
    ):
        raise ValueError("Sequenza dei blocchi interrotta")
    x = (2 * f.gas_used / f.gas_limit).to_numpy()
    if not np.all((x >= 0) & (x <= 2)) or not f.base_fee_per_gas.gt(0).all():
        raise ValueError("Stato di mercato non valido")
    u = np.where(x == 0, 1e-6, np.where(x == 2, 1 - 1e-6, x / 2))
    past = np.lib.stride_tricks.sliding_window_view(logit(u), max(LAGS))[:-1, ::-1]
    h = np.arange(max(LAGS) - 1, len(f) - 1)
    data = pd.DataFrame(
        dict(
            day=day,
            height=f.block_number.to_numpy()[h],
            x=x[h],
            target=x[h + 1],
            base=np.log(f.base_fee_per_gas.to_numpy()[h] / 1e9),
            cutoff_ms=1000 * (f.timestamp.to_numpy()[h] + 1),
            target_ms=1000 * (f.timestamp.to_numpy()[h + 1] + 1),
        )
    )
    for q in ("p50", "p90"):
        fee = np.log1p(f[f"effective_priority_fee_per_gas_{q}"].where(f.tx_count.gt(0))).to_numpy()
        data[q], data["next_" + q] = fee[h], fee[h + 1]
    keep = data.cutoff_ms >= (start + 7200) * 1000
    return data.loc[keep].reset_index(drop=True), past[keep]


def student_fit(raw, target, future, penalty):
    """MLE interna Student-t con penalità lambda*||beta||²/2 su regressori standardizzati."""
    center, sd = raw.mean(axis=0), raw.std(axis=0)
    inside = (target > 0) & (target < 2)
    if np.any(sd <= 0) or inside.sum() <= raw.shape[1] + 2:
        raise ValueError("Disegno degenere")
    design = np.ascontiguousarray((raw[inside] - center) / sd)
    y = logit(target[inside] / 2)
    n, p = design.shape

    def objective(theta):
        intercept, log_scale, log_df = theta[-3:]
        scale, df = np.exp([log_scale, log_df])
        r = (y - intercept - design @ theta[:p]) / scale
        ratio = r * r / (df + r * r)
        log_term = np.log1p(r * r / df)
        loss = (
            log_scale
            + 0.5 * np.log(df * np.pi)
            + gammaln(df / 2)
            - gammaln((df + 1) / 2)
            + 0.5 * (df + 1) * log_term.mean()
            + penalty * np.dot(theta[:p], theta[:p]) / 2
        )
        weight = -(df + 1) * r / (df + r * r) / scale
        gradient = np.r_[
            design.T @ weight / n + penalty * theta[:p],
            weight.mean(),
            1 - (df + 1) * ratio.mean(),
            0.5
            * (
                1
                + df * (digamma(df / 2) - digamma((df + 1) / 2) + log_term.mean())
                - (df + 1) * ratio.mean()
            ),
        ]
        return loss, gradient

    result = minimize(
        objective,
        np.r_[np.zeros(p), np.median(y), np.log(y.std()), np.log(8)],
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * (p + 1) + [(-10, 5), (np.log(0.5), np.log(200))],
        options={"ftol": 1e-11, "gtol": 1e-6},
    )
    if not result.success:
        raise ValueError(f"Stima Student-t fallita: {result.message}")
    beta = result.x[:p]
    loc = result.x[-3] + ((future - center) / sd) @ beta
    params = (loc, *np.exp(result.x[-2:]), (target == 0).mean(), (target == 2).mean())
    train_nll = result.fun - penalty * np.dot(beta, beta) / 2
    return params, train_nll


def distribution_scores(target, loc, scale, df, p0, p2, points=128):
    """Quadratura deterministica del CRPS e della media tramite i quantili della miscela."""

    def quantiles(u):
        z = t.ppf(np.clip((u - p0) / (1 - p0 - p2), 0, 1), df)
        return 2 * expit(loc[:, None] + scale * z)

    u = (np.arange(points) + 0.5) / points
    quant = quantiles(u)
    diff = target[:, None] - quant
    crps = 2 * np.maximum(u * diff, (u - 1) * diff).mean(axis=1)
    lo, hi = quantiles(np.array([0.05, 0.95])).T
    return crps, quant.mean(axis=1), (target >= lo) & (target <= hi)


def fee_residuals(train, valid, q):
    """Benchmark Step 8: previsione OLS di log1p(fee h+1) da fee e fullness al parent."""
    cols = [q, "x"]
    sample = train.dropna(subset=[q, "next_" + q])

    def design(frame):
        return np.column_stack([np.ones(len(frame)), frame[cols]])

    beta = np.linalg.lstsq(design(sample), sample["next_" + q], rcond=None)[0]
    return valid["next_" + q].to_numpy() - design(valid) @ beta


def evaluate_day(cache, day, orders=LAGS, penalties=(0.0, 0.01)):
    dates = pd.date_range(end=day, periods=8).strftime("%Y-%m-%d")
    train = pd.concat([cache[d][0] for d in dates[:-1]], ignore_index=True)
    past = np.vstack([cache[d][1] for d in dates[:-1]])
    valid, recent = cache[dates[-1]]
    if (
        not train.target_ms.max()
        < pd.Timestamp(day, tz="UTC").timestamp() * 1000
        <= valid.cutoff_ms.min()
    ):
        raise ValueError("Training e validation sovrapposti")
    forecasts = valid[["height", "day", "target"]].copy()
    for q in ("p50", "p90"):
        forecasts["error_" + q] = fee_residuals(train, valid, q)
    rows = []

    def design(frame, history, order):
        if order == "media20":
            return np.column_stack([frame.base, history[:, 0], history[:, 1:20].mean(axis=1)])
        return np.column_stack([frame.base, history[:, :order]])

    for order in (*orders, "media20"):
        a, b = design(train, past, order), design(valid, recent, order)
        for penalty in penalties:
            name = f"{order}_{penalty:g}"
            params, train_nll = student_fit(a, train.target.to_numpy(), b, penalty)
            y = valid.target.to_numpy()
            score, mean, covered = distribution_scores(y, *params)
            err = y - mean
            forecasts["error_" + name] = err
            forecasts["crps_" + name] = score
            rows.append(
                dict(
                    day=day,
                    model=name,
                    train=len(train),
                    train_nll=train_nll,
                    n=len(valid),
                    crps=score.mean(),
                    rmse=np.sqrt(np.mean(err**2)),
                    bias=err.mean(),
                    coverage90=covered.mean(),
                    sigma=params[1],
                    df=params[2],
                    p0=params[3],
                    p2=params[4],
                )
            )
    return pd.DataFrame(rows), forecasts


def correlation_hac(first, second, days, bandwidth=200):
    """Pearson, IC95% e test bilaterale via funzione d'influenza e HAC Bartlett intra-giorno."""
    keep = np.isfinite(first) & np.isfinite(second)

    def standardize(series):
        x = np.asarray(series)[keep]
        return (x - x.mean()) / x.std()

    a, b = standardize(first), standardize(second)
    rho = np.mean(a * b)
    influence = np.zeros(len(first))
    influence[keep] = a * b - rho * (a * a + b * b) / 2
    total = 0.0
    for day in np.unique(days):
        v = influence[np.asarray(days) == day]
        k = min(bandwidth, len(v) - 1)
        ac = correlate(v, v, method="fft")[len(v) - 1 : len(v) + k]
        total += ac[0] + 2 * np.dot(1 - np.arange(1, k + 1) / (bandwidth + 1), ac[1:])
    se = np.sqrt(total) / keep.sum()
    return dict(
        n=int(keep.sum()),
        rho=rho,
        lower=rho - 1.96 * se,
        upper=rho + 1.96 * se,
        p_value=2 * norm.sf(abs(rho) / se),
    )
