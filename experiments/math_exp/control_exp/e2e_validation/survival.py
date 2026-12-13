"""Prospective five-block landmark survival models on observed fixed-hash trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from ..end_to_end import execution

OUT = Path("outputs/control_exp/e2e_validation/survival")
LANDMARKS = OUT.parent / "histories/landmarks.parquet"
Q = np.asarray(execution.Q_EDGES)
AGES = np.asarray(execution.AGE_EDGES)
SHAPE = (5, 6, 8, 2, 2, 2)  # duration, age/fresh source, tip, prior rival, base, fullness
MODELS = ("age", "history")
RULE = "equal-population mean upper Brier identification bound at K=5 on common validation origins"


def cell_indices(step, age, fresh, q, rival, base, full, median):
    return np.broadcast_arrays(
        np.asarray(step, dtype=int) - 1,
        np.where(fresh, 0, 1 + np.searchsorted(AGES, age, side="right")),
        np.searchsorted(Q, q),
        np.asarray(rival, dtype=int),
        np.asarray(base >= median, dtype=int),
        np.asarray(full >= 1, dtype=int),
    )


def design(indices, variant):
    duration, age, fee, rival, expensive, full = indices
    features = [np.ones_like(duration)]
    features.extend(duration == i for i in range(1, 5))
    # Cumulative fee increments are constrained nonnegative within each model.
    features.extend(fee >= i for i in range(1, 8))
    features.extend(age == i for i in range(1, 6))
    if variant == "history":
        features.extend([rival, expensive, full, expensive * full])
        features.extend((duration > 0) * (age == i) for i in range(6))
        features.append((duration > 0) * rival)
    elif variant != "age":
        raise ValueError(f"Unknown model {variant}")
    return np.stack(features, axis=-1).astype(float)


def fit_surface(frame, original, median):
    """Right-censor at end of verified prefix. No risk mass after a known own inclusion."""
    observed = []
    for step in range(1, 6):
        part = frame.loc[frame.known_through.ge(step)]
        h = part.parent_height.to_numpy() - original.first
        keys = cell_indices(
            step,
            part.age_ms,
            part.population.eq("fresh"),
            part.q_wei,
            part.prior_alternatives.gt(0),
            original.base[h],
            original.full[h],
            median,
        )
        flat = np.ravel_multi_index(tuple(keys), SHAPE)
        sample = pd.DataFrame(
            dict(
                cell=flat,
                event=part.event_step.eq(step),
                group=part.group,
                parent=part.parent_height,
                q=part.q_wei,
                age=part.age_ms,
                base=original.base[h],
            )
        )
        observed.append(
            sample.groupby("cell").agg(
                n=("event", "size"),
                events=("event", "sum"),
                groups=("group", "nunique"),
                parents=("parent", "nunique"),
                q_min=("q", "min"),
                q_max=("q", "max"),
                age_min=("age", "min"),
                age_max=("age", "max"),
                base_min=("base", "min"),
                base_max=("base", "max"),
            )
        )
    table = pd.concat(observed).reindex(range(np.prod(SHAPE)))
    table[["n", "events", "groups", "parents"]] = table[
        ["n", "events", "groups", "parents"]
    ].fillna(0)
    whole = np.unravel_index(table.index.to_numpy(), SHAPE)
    used = table.n.gt(0).to_numpy()
    counts = table.n.to_numpy()[used]
    yes = table.events.to_numpy()[used]
    for model in MODELS:
        all_x = design(whole, model)
        x = all_x[used]

        def objective(coef, x=x):
            eta = x @ coef
            loss = np.sum(counts * np.logaddexp(0, eta) - yes * eta)
            penalty = coef.copy()
            penalty[0] = 0
            return loss + penalty.dot(penalty) / 2, x.T @ (counts * expit(eta) - yes) + penalty

        bounds = [(None, None)] * x.shape[1]
        bounds[5:12] = [(0, None)] * 7
        optimum = minimize(
            objective,
            np.zeros(x.shape[1]),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options=dict(maxiter=1200, ftol=1e-12),
        )
        if not optimum.success:
            raise RuntimeError(f"{model} fit failed: {optimum.message}")
        table[model] = expit(all_x @ optimum.x)
    return table


class SurvivalEnvironment(execution.ExecutionEnvironment):
    def __init__(self, original, table, median, variant):
        self.first, self.base, self.full, self.time = (
            original.first,
            original.base,
            original.full,
            original.time,
        )
        self.gas = original.gas
        self.median = median
        self.variant = variant
        self.surface = {c: table[c].to_numpy().reshape(SHAPE) for c in table}

    def _predict(self, origin, step, q, age, fresh, rival):
        h = origin - self.first
        base = self.base[h]
        i = cell_indices(step, age, fresh, q, rival, base, self.full[h], self.median)
        s = self.surface
        supported = (
            (s["groups"][i] >= 20)
            & (s["parents"][i] >= 5)
            & (age >= s["age_min"][i])
            & (age <= s["age_max"][i])
            & (q >= s["q_min"][i])
            & (q <= s["q_max"][i])
            & (base >= s["base_min"][i])
            & (base <= s["base_max"][i])
        )
        return s[self.variant][i], supported

    def probability(self, parent_height, bid_wei, age_ms):
        """First opportunity at a new landmark with no previously observed nonce rival."""
        h, q, age = np.broadcast_arrays(parent_height, bid_wei, age_ms)
        if ((q < 0) | (age < 0) | (h < self.first) | (h >= self.first + len(self.base))).any():
            raise ValueError("Invalid origin, age or fee")
        return self._predict(h, 1, q, age, age == 0, False)

    def hazards(self, heights, bids_wei, age_reset=False, initial_age_ms=0):
        """Transport to controlled bids. Support for post-bump survivor paths is unobserved."""
        h, q = np.asarray(heights, int), np.asarray(bids_wei)
        if (
            q.shape != (len(h), 5)
            or not np.isfinite(q).all()
            or (q < -1).any()
            or np.any(q != np.floor(q))
            or np.any(np.diff(q, axis=1) < 0)
            or (h < self.first).any()
            or (h + 5 >= self.first + len(self.base)).any()
        ):
            raise ValueError("Invalid July origin or persistent bid path")
        active = q >= 0
        steps = np.arange(5)
        first = active.argmax(axis=1)[:, None]
        initial_age = np.broadcast_to(np.asarray(initial_age_ms), (len(h),))[:, None]
        if (initial_age < 0).any():
            raise ValueError("Negative age")
        bumped = np.column_stack((np.zeros(len(h), bool), active[:, :-1] & (np.diff(q) > 0)))
        ever_bumped = np.maximum.accumulate(bumped, axis=1)
        if age_reset:
            landmark = np.maximum.accumulate(np.where(bumped, steps, first), axis=1)
            age = np.where(ever_bumped, 0, initial_age)
            rival = ever_bumped
        else:
            landmark, age, rival = first, initial_age, False
        p, support = self._predict(
            h[:, None] + landmark,
            np.maximum(steps - landmark, 0) + 1,
            np.maximum(q, 0),
            age,
            age == 0,
            rival,
        )
        return p * active, support & active & ~ever_bumped

    def factual(self, part):
        h = part.parent_height.to_numpy()[:, None]
        q = part.q_wei.to_numpy()[:, None]
        return self._predict(
            h,
            np.arange(1, 6),
            q,
            part.age_ms.to_numpy()[:, None],
            part.population.eq("fresh").to_numpy()[:, None],
            part.prior_alternatives.gt(0).to_numpy()[:, None],
        )


def load_environment(repo, variant=None):
    out = Path(repo) / OUT
    config = json.loads((out / "selection.json").read_text())
    model = variant or config["selected"]
    if model not in MODELS:
        raise ValueError(f"Unknown prospective evaluator {model}")
    return SurvivalEnvironment(
        execution.load_environment(repo),
        pd.read_parquet(out / "surface.parquet"),
        config["train_median"],
        model,
    )


def predictions(frame, original, surface, median):
    keep = [
        "day",
        "split",
        "population",
        "group",
        "parent_height",
        "tx_hash",
        "q_wei",
        "age_ms",
        "y",
        "event_step",
        "known_through",
        "y5",
        "prior_alternatives",
        "alts_within5",
    ]
    scored = frame[keep].copy()
    h = scored.parent_height.to_numpy()
    z = h - original.first
    scored["expensive"] = original.base[z] >= median
    scored["full_parent"] = original.full[z] >= 1
    scored["fee_band"] = np.searchsorted(Q, scored.q_wei)
    scored["age_band"] = np.searchsorted(AGES, scored.age_ms, side="right")
    for model in ("frozen", *MODELS):
        if model == "frozen":
            q = np.repeat(scored.q_wei.to_numpy()[:, None], 5, axis=1)
            hazards, support = original.hazards(h, q, initial_age_ms=scored.age_ms)
        else:
            env = SurvivalEnvironment(original, surface, median, model)
            hazards, support = env.factual(scored)
        scored[f"{model}_1"] = hazards[:, 0]
        scored[f"{model}_5"] = 1 - np.prod(1 - hazards, axis=1)
        scored[f"{model}_support_1"] = support[:, 0]
        scored[f"{model}_support_5"] = support.all(axis=1)
        for step in range(5):
            scored[f"{model}_hazard_{step + 1}"] = hazards[:, step]
    return scored


def score(y, p, support):
    y, p = np.asarray(y, float), np.asarray(p, float)
    seen = np.isfinite(y)
    if np.any((p < 0) | (p > 1)) or not np.isfinite(p).all():
        raise ValueError("Invalid predicted probability")
    stats = dict(
        rows=len(y),
        known=int(seen.sum()),
        inclusions=int(y[seen].sum()),
        factual_lower=np.nan_to_num(y).mean(),
        factual_upper=np.nan_to_num(y, nan=1).mean(),
        predicted=p.mean(),
        supported=np.mean(support),
        predicted_known=p[seen].mean() if seen.any() else np.nan,
    )
    clip = 1.0e-12
    for name, lo, hi in (
        ("brier", p**2, (1 - p) ** 2),
        ("logloss", -np.log(np.clip(1 - p, clip, 1)), -np.log(np.clip(p, clip, 1))),
    ):
        value = np.where(y == 1, hi, lo)
        stats[name + "_known"] = value[seen].mean() if seen.any() else np.nan
        stats[name + "_lower"] = np.where(seen, value, np.minimum(lo, hi)).mean()
        stats[name + "_upper"] = np.where(seen, value, np.maximum(lo, hi)).mean()
    return stats


def reports(frame):
    rows, reliability, regime, residual, dependence = [], [], [], [], []
    for (split, population), part in frame.groupby(["split", "population"]):
        for model in ("frozen", *MODELS):
            for k, target in [(1, "y"), (5, "y5")]:
                pcol, scol = f"{model}_{k}", f"{model}_support_{k}"
                key = dict(split=split, population=population, horizon=k, model=model)

                def summarize(g, target=target, pcol=pcol, scol=scol):
                    return score(g[target], g[pcol], g[scol])

                rows.append({**key, **summarize(part)})
                for band, group in part.groupby(np.minimum((part[pcol] * 10).astype(int), 9)):
                    reliability.append({**key, "decile": band, **summarize(group)})
                for cov in [
                    "expensive",
                    "full_parent",
                    "fee_band",
                    "age_band",
                    "day",
                    "prior_rival",
                    "future_rival",
                ]:
                    keys = (
                        part.prior_alternatives.gt(0)
                        if cov == "prior_rival"
                        else part.alts_within5.gt(0)
                        if cov == "future_rival"
                        else part[cov]
                    )
                    for band, group in part.groupby(keys):
                        regime.append({**key, "covariate": cov, "value": band, **summarize(group)})
            hazards = part[[f"{model}_hazard_{j}" for j in range(1, 6)]].to_numpy()
            for mechanism, p in [
                ("hazards", part[f"{model}_5"]),
                ("shared_rank", hazards.max(axis=1)),
            ]:
                dependence.append(
                    dict(
                        split=split,
                        population=population,
                        model=model,
                        scenario=mechanism,
                        **score(part.y5, p, part[f"{model}_support_5"]),
                    )
                )
            # A survival history contains at most one event. Independent Bernoulli residual
            # autocorrelation on its five records would be structurally biased by absorption.
            for j in range(1, 6):
                risk = part.loc[part.known_through.ge(j)]
                prior_high = risk[f"{model}_1"].ge(0.5)
                for label, survivors in [
                    ("all", risk),
                    ("initial_p_below_half", risk[~prior_high]),
                    ("initial_p_at_least_half", risk[prior_high]),
                ]:
                    if not len(survivors):
                        continue
                    observed = survivors.event_step.eq(j).mean()
                    pred = survivors[f"{model}_hazard_{j}"].mean()
                    residual.append(
                        dict(
                            split=split,
                            population=population,
                            model=model,
                            step=j,
                            stratum=label,
                            verified_risk=len(survivors),
                            observed=observed,
                            predicted=pred,
                            observed_minus_expected=observed - pred,
                        )
                    )
    return dict(
        scores=pd.DataFrame(rows),
        reliability=pd.DataFrame(reliability),
        regimes=pd.DataFrame(regime),
        survivor_residuals=pd.DataFrame(residual),
        dependence=pd.DataFrame(dependence),
    )


def factual_contrasts(frame, selected, original):
    results = []
    for (split, pop), data in frame.groupby(["split", "population"]):
        hour = original.time[data.parent_height.to_numpy() - original.first] // 3_600_000
        for k, target in [(1, "y"), (5, "y5")]:
            p = data[f"{selected}_{k}"].to_numpy()
            ref = data[f"frozen_{k}"].to_numpy()
            y = data[target].to_numpy()
            d0, d1 = p**2 - ref**2, (1 - p) ** 2 - (1 - ref) ** 2
            known = np.isfinite(y)
            obs = np.where(y == 1, d1, d0)
            lo = np.where(known, obs, np.minimum(d0, d1))
            hi = np.where(known, obs, np.maximum(d0, d1))
            blocks = pd.DataFrame(dict(hour=hour, low=lo, high=hi, n=1)).groupby("hour").sum()
            groups = blocks.to_numpy()
            draws = np.random.default_rng(20261211).integers(len(groups), size=(4000, len(groups)))
            totals = groups[draws].sum(axis=1)
            lower, upper = totals[:, 0] / totals[:, 2], totals[:, 1] / totals[:, 2]
            results.append(
                dict(
                    split=split,
                    population=pop,
                    horizon=k,
                    model=selected,
                    reference="frozen",
                    hours=len(groups),
                    rows=len(y),
                    paired_brier_lower=lo.mean(),
                    paired_brier_upper=hi.mean(),
                    time_lower95=np.quantile(lower, 0.025),
                    time_upper95=np.quantile(upper, 0.975),
                )
            )
    return pd.DataFrame(results)


def plot_reliability(table, selected, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True, layout="constrained")
    for row, pop in enumerate(("fresh", "pending")):
        for col, horizon in enumerate((1, 5)):
            ax = axes[row, col]
            ax.plot([0, 1], [0, 1], color="#a4a4a4", ls="--", lw=1)
            for model, color, label, marker in (
                ("frozen", "#a3522e", "Congelato", "o"),
                (selected, "#176487", "Sopravvivenza", "s"),
            ):
                g = table[
                    (table.population == pop)
                    & (table.horizon == horizon)
                    & (table.model == model)
                    & (table.rows >= 10)
                ]
                x = g.predicted.to_numpy()
                lo, hi = g.factual_lower.to_numpy(), g.factual_upper.to_numpy()
                mid = (lo + hi) / 2
                ax.errorbar(
                    x,
                    mid,
                    yerr=[mid - lo, hi - mid],
                    fmt=marker,
                    color=color,
                    capsize=3,
                    ms=4,
                    label=label,
                )
            ax.set_title(
                ("Appena osservate" if pop == "fresh" else "Già pendenti")
                + f" · {horizon} "
                + ("blocco" if horizon == 1 else "blocchi")
            )
            ax.set_xlim(-0.025, 1.025)
            ax.set_ylim(-0.025, 1.025)
            ax.grid(alpha=0.15)
            if row == 1:
                ax.set_xlabel("Probabilità prevista")
            if col == 0:
                ax.set_ylabel("Intervallo fattuale d’inclusione")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.savefig(out / "affidabilita.png", dpi=160)
    plt.close(fig)


def broader_one_step(root):
    """Check only the next-block question also on short-cap observations excluded at K=5."""
    out = root / OUT
    original = execution.load_environment(root)
    config = json.loads((out / "selection.json").read_text())
    surface = pd.read_parquet(out / "surface.parquet")
    records = []
    for split in ("validation", "test"):
        data = pd.read_parquet(root / LANDMARKS, filters=[("split", "==", split)])
        h = data.parent_height.to_numpy() - original.first
        data = data.loc[
            data.common_economic_origin
            & (data.fee_cap.to_numpy() - data.q_wei.to_numpy() >= original.base[h + 1])
        ]
        for (population, wide), g in data.groupby(["population", "wide_cap"]):
            height = g.parent_height.to_numpy()
            for model in ("frozen", *MODELS):
                if model == "frozen":
                    p, support = original.probability(
                        height, g.q_wei.to_numpy(), g.age_ms.to_numpy()
                    )
                else:
                    env = SurvivalEnvironment(original, surface, config["train_median"], model)
                    p, support = env._predict(
                        height,
                        1,
                        g.q_wei,
                        g.age_ms,
                        g.population.eq("fresh"),
                        g.prior_alternatives.gt(0),
                    )
                records.append(
                    dict(
                        split=split,
                        population=population,
                        wide_cap=wide,
                        model=model,
                        **score(g.y, p, support),
                    )
                )
    pd.DataFrame(records).to_csv(out / "one_step_cap_sensitivity.csv", index=False)


def choose(scores):
    loss = (
        scores.query("horizon == 5 and model in @MODELS")
        .pivot(index="model", columns="population", values="brier_upper")
        .reindex(index=MODELS, columns=["fresh", "pending"])
    )
    if loss.isna().any().any():
        raise ValueError("Incomplete validation for predeclared selection")
    means = loss.mean(axis=1)
    return means.idxmin(), means.to_dict()


def run(root, pilot=False):
    root = Path(root)
    out = root / OUT
    if pilot:
        out = out / "pilot"
    out.mkdir(parents=True, exist_ok=True)
    original = execution.load_environment(root)
    path = root / LANDMARKS

    def load(split):
        data = pd.read_parquet(path, filters=[("split", "==", split)])
        data = data.loc[data.wide_cap & data.common_economic_origin].copy()
        if pilot:
            data = data.iloc[::4].copy()
        if data.empty or (data.event_step.notna() & data.event_step.ne(data.known_through)).any():
            raise ValueError(f"Empty or invalid observed prefix in {split}")
        return data

    train = load("train")
    median = float(np.median(original.base[train.parent_height.to_numpy() - original.first]))
    surface = fit_surface(train, original, median)
    surface.to_parquet(out / "surface.parquet")
    del train
    collected = []
    for split in ("validation", "test"):
        if pilot and split == "test":
            break
        frame = predictions(load(split), original, surface, median)
        results = reports(frame)
        if split == "validation":
            selected, losses = choose(results["scores"])
            config = dict(
                selected=selected,
                validation_objective=losses,
                rule=RULE,
                train_median=median,
                roles={"train": "July 6–18", "validation": "July 19", "replay": "July 20–21"},
                prospective_variants=list(MODELS),
                ridge=1,
                pilot=pilot,
            )
            (out / "selection.json").write_text(json.dumps(config, indent=2) + "\n")
        results["factual_contrasts"] = factual_contrasts(frame, selected, original)
        frame.to_parquet(out / f"predictions_{split}.parquet", index=False)
        collected.append(results)
    for name in collected[0]:
        pd.concat([r[name] for r in collected]).to_csv(out / f"{name}.csv", index=False)
    if not pilot:
        plot_reliability(collected[-1]["reliability"], selected, out)
        broader_one_step(root)
    print(json.dumps(config), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.root, args.pilot)
