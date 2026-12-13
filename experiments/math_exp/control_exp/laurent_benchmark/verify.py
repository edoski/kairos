"""Release gate: independently reconcile structural quotes, ETH, matching and intervals."""

import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit

DATA = Path("outputs/control_exp")
OUT = DATA / "laurent_benchmark"
COHORT = DATA / "end_to_end/cohort"
ALPHAS = (0.8, 0.9, 0.95, 0.99)
DAYS = ("2026-07-19", "2026-07-20", "2026-07-21")
TRAIN = tuple(f"2026-07-{d:02}" for d in range(6, 19))
SCENARIOS = {"primary", "frozen", "slot", "catch_up", "age_reset"}
COSTS = ["paid", "inclusion", "objective", "base_paid", "priority_paid", "pending", "no_submit"]
Q = [f"q_{i}" for i in range(1, 6)]
HIT = [f"inc_{i}" for i in range(1, 6)]
MODELS = ("bellman_ar", "bellman_sequential")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_files(receipt):
    for path, digest in receipt.items():
        if sha(path) != digest:
            raise ValueError(f"Digest mismatch: {path}")


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=2e-12, atol=2e-13, equal_nan=True)


def factual_fit(model):
    rows = []
    for day in TRAIN:
        cache = pd.read_parquet(OUT / "calibrated" / f"train_{day}.parquet")
        observed = pd.read_parquet(DATA / f"e2e_validation/histories/landmarks_{day}.parquet")
        observed = observed.loc[
            (observed.population == "fresh")
            & observed.common_economic_origin
            & observed.wide_cap
            & (observed.basis != "spent_before_origin")
            & (observed.prior_alternatives == 0)
        ]
        cols = ["parent_height", "q_wei", "y5", "day"]
        pd.testing.assert_frame_equal(
            cache.set_index("tx_hash")[cols].sort_index(),
            observed.set_index("tx_hash")[cols].sort_index(),
            check_exact=True,
        )
        assert cache.day.eq(day).all() and cache.successes.between(0, 100).all()
        rows.append(cache)
    sample = pd.concat(rows, ignore_index=True)
    obs = sample.dropna(subset=["y5"])
    assert not sample.tx_hash.duplicated().any()
    assert len(sample) == model["total"] and len(obs) == model["known"]
    assert obs.q_wei.max() == model["max_train_q"]
    x = np.column_stack(
        (
            np.ones(len(obs)),
            np.log((obs.successes + 0.5) / (100.5 - obs.successes)),
            np.log1p(obs.q_wei / 1e6),
        )
    )
    beta = np.asarray(model["beta"])
    grad = x.T @ (expit(x @ beta) - obs.y5) + np.r_[0, beta[1:]]
    for j in (1, 2):
        assert beta[j] >= 0
        if beta[j] == 0:
            grad[j] = min(0, grad[j])
    max_error = float(np.max(np.abs(grad)) / len(obs))
    assert max_error < 1e-6
    return dict(
        train_hashes=len(sample), resolved=len(obs), projected_gradient_per_observation=max_error
    )


def check_quotes(episodes, model, cap):
    results = []
    b0, b1, b2 = model["beta"]
    assert b1 >= 0 and b2 >= 0
    for day in DAYS:
        origins = episodes.loc[episodes.day.eq(day), "parent_height"].sort_values().to_numpy()
        with np.load(OUT / "forecast" / f"thresholds_{day}.npz") as source:
            np.testing.assert_array_equal(source["origin"], origins)
            threshold = source["thresholds"]
        assert threshold.shape == (len(origins), 100)
        role = "validation" if day == DAYS[0] else "test"
        for family in ("raw", "cal"):
            file = (
                OUT / "forecast" / f"actions_{day}.parquet"
                if family == "raw"
                else OUT / "calibrated" / f"actions_{role}.parquet"
            )
            actions = pd.read_parquet(file, filters=[("day", "==", day)])
            assert set(actions.alpha.unique()) == set(ALPHAS)
            for alpha, g in actions.groupby("alpha"):
                g = g.sort_values("parent_height")
                np.testing.assert_array_equal(g.parent_height, origins)
                q = g.q_wei.to_numpy()
                assert np.issubdtype(q.dtype, np.integer) and np.all((0 <= q) & (q <= cap))

                def predict(q, threshold=threshold, family=family):
                    k = np.count_nonzero(threshold <= q[:, None], axis=1)
                    if family == "raw":
                        return k / 100
                    z = np.log((k + 0.5) / (100.5 - k))
                    return expit(
                        b0 + b1 * z + b2 * np.log1p(np.minimum(q, model["max_train_q"]) / 1e6)
                    )

                at_q = predict(q)
                below = predict(np.maximum(q - 1, 0))
                feasible = g.feasible.to_numpy(dtype=bool)
                close(at_q, g.p_pred)
                # Compare the sign of a threshold up to 2 ULP of the independent
                # logistic reduction to handle library multiplication order.
                tol = 2 * np.spacing(alpha)
                assert np.all(at_q[feasible] >= alpha - tol)
                assert np.all(below[feasible & (q > 0)] < alpha + tol)
                assert np.all(q[~feasible] == cap) and np.all(at_q[~feasible] < alpha + tol)
                results.append(
                    dict(
                        day=day,
                        family=family,
                        alpha=float(alpha),
                        n=len(q),
                        unreachable=int((~feasible).sum()),
                    )
                )
    return results


def account(stage, wanted, market, penalties):
    """Use actual next-block headers and fee paths, reading one policy/scenario group at a time."""
    path = OUT / f"evaluation/{stage}.parquet"
    receipt = read(path.with_suffix(".json"))
    check_files(receipt["input_sha256"])
    if sha(path) != receipt["sha256"]:
        raise ValueError("Evaluation file changed after execution")
    target = OUT / f"metrics/{stage}"
    assert read(target / "run.json")["source_sha256"] == receipt["sha256"]
    summary = pd.read_csv(target / "summary.csv").set_index(["scenario", "key"])
    daily = pd.read_csv(target / "daily.csv").set_index(["scenario", "key", "day"])
    regimes = pd.read_csv(target / "regimes.csv").set_index(["scenario", "key", "axis", "regime"])
    levels, day_levels, regime_levels = {}, {}, {}
    groups, accounting_errors = {}, []
    split = "validation" if stage == "pilot" else stage
    plans = {}
    old = DATA / "end_to_end"
    rolling = pd.read_parquet(old / "rolling_actions.parquet").set_index("origin").loc[wanted]
    for model in MODELS:
        for sigma in (3, 4, 5):
            family = model.removeprefix("bellman_")
            source = old / f"bellman/{split}_{family}_priority_log_{sigma}.parquet"
            frame = pd.read_parquet(source)
            assert frame.policy.eq(model).all() and frame.split.eq(split).all()
            pivot = frame.pivot(index="parent_height", columns="step", values="q_wei")
            plans[f"{model}_m{sigma}"] = pivot.loc[wanted, range(1, 6)].fillna(-1).to_numpy()
    opening = plans["bellman_ar_m4"]
    first_active = np.argmax(opening >= 0, axis=1)
    plans["bellman_ar_hold_opening"] = np.where(
        opening >= 0, opening[np.arange(len(opening)), first_active, None], -1
    )
    for name in ("immediate_p50", "rolling_p50", "rolling_origin_p50"):
        q = rolling.tip_p50_wei if name == "rolling_p50" else rolling.immediate_p50_wei
        begin = np.ones(len(rolling)) if name == "immediate_p50" else rolling.submit_step.to_numpy()
        plans[name] = np.where(
            np.arange(1, 6) >= begin[:, None],
            np.minimum(q, int(penalties["4"])).to_numpy()[:, None],
            -1,
        )
    for day in DAYS[:1] if split == "validation" else DAYS[1:]:
        historical = pd.read_parquet(OUT / "forecast" / f"actions_{day}.parquet")
        for alpha, series in historical.groupby("alpha"):
            key = f"laurent_{int(alpha * 100)}"
            records = series.set_index("parent_height").q_wei
            plans[key] = pd.concat([plans.get(key, pd.Series(dtype="int64")), records])
    if receipt["policy_configurations"] == 18:
        trained = pd.read_parquet(OUT / "calibrated" / f"actions_{split}.parquet")
        for alpha, series in trained.groupby("alpha"):
            plans[f"laurent_cal_{int(alpha * 100)}"] = series.set_index("parent_height").q_wei
    for key in list(plans):
        if key.startswith("laurent_"):
            plans[key] = np.repeat(plans[key].loc[wanted].to_numpy()[:, None], 5, axis=1)
    source = pq.ParquetFile(path)
    for i in range(source.num_row_groups):
        g = source.read_row_group(i).to_pandas()
        assert (
            len(g[["origin"]].drop_duplicates()) == len(g)
            and len(g[["policy", "scenario", "sigma"]].drop_duplicates()) == 1
        )
        g = g.sort_values("origin")
        name, sigma, scenario = g[["policy", "sigma", "scenario"]].iloc[0]
        key = f"{name}_m{sigma}" if name in MODELS else name
        np.testing.assert_array_equal(g.origin, wanted)
        assert np.all(g.M_wei == penalties[str(sigma)]) and np.all(g.M_common_wei == penalties["4"])
        bids, first = g[Q].to_numpy(), g[HIT].to_numpy()
        np.testing.assert_array_equal(bids, plans[key])
        assert (first >= -1e-14).all() and (first[bids < 0] == 0).all()
        assert np.issubdtype(bids.dtype, np.integer) and (bids >= -1).all()
        assert (bids <= penalties[str(sigma)]).all() and (np.diff(bids, axis=1) >= 0).all()
        if name.startswith("laurent_"):
            assert (bids[:, 0] >= 0).all() and (np.diff(bids) == 0).all()
        h = g.origin.to_numpy()
        base = (
            market.loc[(h[:, None] + np.arange(1, 6)).ravel(), "base_wei"].to_numpy().reshape(-1, 5)
        )
        np.testing.assert_array_equal(g.cutoff_ms, market.loc[h, "cutoff_ms"].to_numpy())
        base_gwei = np.einsum("ij,ij->i", first, base) / 1e9
        tip_gwei = np.einsum("ij,ij->i", first, np.maximum(bids, 0)) / 1e9
        p = first.sum(axis=1)
        assert (p >= 0).all() and (p <= 1 + 1e-13).all()
        paid = base_gwei + tip_gwei
        no_submit = (bids[:, -1] < 0).astype(float)
        pending = (1 - p) * (1 - no_submit)
        j = paid + (pending + no_submit) * penalties["4"] / 1e9
        calc = np.column_stack((paid, p, j, base_gwei, tip_gwei, pending, no_submit))
        close(calc, g[COSTS].to_numpy())
        accounting_errors.append(float(np.abs(calc - g[COSTS].to_numpy()).max()))
        close(paid + (1 - p) * penalties[str(sigma)] / 1e9, g.objective_policy_M)
        close(p + pending + no_submit, 1)
        s = summary.loc[(scenario, key)]
        close(s[COSTS], calc.mean(axis=0))
        assert s.n == len(h)
        close(s.paid_if_included, paid.sum() / p.sum())
        close(s.total_paid_eth, paid.sum() * 21000 / 1e9)
        group = pd.DataFrame(calc, columns=COSTS).assign(
            hour=g.cutoff_ms.to_numpy() // 3_600_000, n=1
        )
        for day in g.day.unique():
            mask = g.day.eq(day).to_numpy()
            d = daily.loc[(scenario, key, day)]
            close(d[COSTS], calc[mask].mean(axis=0))
            close(d.total_paid_eth, paid[mask].sum() * 21000 / 1e9)
            day_levels[scenario, key, day] = np.r_[calc[mask].sum(axis=0), mask.sum()]
        levels[scenario, key] = np.r_[calc.sum(axis=0), len(calc)]
        for axis in ("regime_fullness", "regime_base"):
            for value in g[axis].unique():
                mask = g[axis].eq(value).to_numpy()
                regime_levels[scenario, key, axis, value] = np.r_[
                    calc[mask].sum(axis=0), mask.sum()
                ]
        groups[scenario, key] = group.groupby("hour").sum()
    expected = {f"{m}_m{s}" for m in MODELS for s in (3, 4, 5)} | {
        "rolling_p50",
        "immediate_p50",
        "rolling_origin_p50",
        "bellman_ar_hold_opening",
    }
    expected.update(f"laurent_{int(a * 100)}" for a in ALPHAS)
    if stage != "pilot" or receipt["policy_configurations"] == 18:
        expected.update(f"laurent_cal_{int(a * 100)}" for a in ALPHAS)
    assert set(groups) == {(sc, k) for sc in SCENARIOS for k in expected}
    rules = [] if stage == "pilot" else read(OUT / "metrics/validation_matching.json")["rules"]
    for stats, table in [(levels, summary), (day_levels, daily), (regime_levels, regimes)]:
        for rule in rules:
            if rule["left"] is None:
                continue
            prefix = (rule["scenario"], rule["left"])
            weight = rule["right_weight"]
            mix = f"mixture_{rule['family']}_for_{rule['model']}_m{rule['sigma']}"
            for idx in [i for i in stats if i[:2] == prefix]:
                right = stats[(idx[0], rule["right"], *idx[2:])]
                assert stats[idx][-1] == right[-1]
                stats[(idx[0], mix, *idx[2:])] = (1 - weight) * stats[idx] + weight * right
        assert table.index.is_unique and set(stats) == set(table.index)
        values = np.stack([stats[i] for i in table.index])
        estimates = ratios(values)
        close(table[[*COSTS, "paid_if_included"]].to_numpy(), estimates)
        close(table.n, values[:, -1])
        close(table.total_paid_eth, values[:, 0] * 21000 / 1e9)
    return groups, dict(
        rows=source.metadata.num_rows,
        n_origins=len(wanted),
        policy_scenarios=len(groups),
        mixture_scenarios=len(levels) - len(groups),
        daily_and_regime_groups=len(day_levels) + len(regime_levels),
        max_account_residual=max(accounting_errors),
        episode_sha256=receipt["sha256"],
    )


def ratios(stats):
    # The last column holds the number of origins. Conditional cost uses a
    # pooled denominator, including when a policy is mixed at the origin.
    means = stats[:, :-1] / stats[:, [-1]]
    conditional = means[:, 0] / means[:, 1]
    return np.column_stack((means, conditional))


def selections(rules, validation, held_out):
    """Check all rule selections and paired deltas/intervals independently."""
    expected = {
        (sc, f, m, s) for sc in SCENARIOS for f in ("raw", "cal") for m in MODELS for s in (3, 4, 5)
    }
    assert {(r["scenario"], r["family"], r["model"], r["sigma"]) for r in rules} == expected
    assert len(rules) == len(expected)
    saved = pd.read_csv(OUT / "metrics/test/matching.csv").set_index(
        ["scenario", "family", "policy", "block", "metric"]
    )
    draws, counts = {}, Counter()
    for r in rules:
        sc, family = r["scenario"], r["family"]
        target = f"{r['model']}_m{r['sigma']}"

        def rate(k, sc=sc):
            g = validation[sc, k]
            return g.inclusion.sum() / g.n.sum()

        v = rate(target)
        choices = {
            k: rate(k)
            for k in (f"laurent_{'cal_' if family == 'cal' else ''}{int(a * 100)}" for a in ALPHAS)
        }
        close(v, r["validation_target"])
        for key in choices:
            close(choices[key], r["rates"][key])
        eligible = [(0.0, k, k, 0.0) for k, z in choices.items() if abs(z - v) < 1e-14]
        for a, b in combinations(sorted(choices), 2):
            x, y = choices[a], choices[b]
            if x != y and min(x, y) <= v <= max(x, y):
                eligible.append((abs(x - y), a, b, (v - x) / (y - x)))
        if eligible:
            _, a, b, w = min(eligible)
            assert (a, b) == (r["left"], r["right"])
            close(w, r["right_weight"])
            close((1 - w) * choices[a] + w * choices[b], v)
        else:
            assert r["left"] is None and r["right"] is None and r["right_weight"] is None
            a = b = min(choices, key=lambda k: (abs(choices[k] - v), k))
            assert a == r["nearest"]
            w = 0.0
        counts["matched" if eligible else "outside"] += 1
        for block in ("day", "hour"):

            def clusters(key, sc=sc, block=block):
                g = held_out[sc, key]
                return (g.groupby(g.index // 24).sum() if block == "day" else g).to_numpy()

            own, left, right = (clusters(k) for k in (target, a, b))
            other = left * (1 - w) + right * w
            n = len(own)
            if n not in draws:
                draws[n] = np.random.default_rng(2026).multinomial(n, [1 / n] * n, size=5000)
            center = ratios(own.sum(axis=0, keepdims=True)) - ratios(
                other.sum(axis=0, keepdims=True)
            )
            samples = ratios(draws[n] @ own) - ratios(draws[n] @ other)
            lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
            for j, metric in enumerate([*COSTS, "paid_if_included"]):
                row = saved.loc[(sc, family, target, block, metric)]
                close([row.estimate, row.lower, row.upper], [center[0, j], lo[j], hi[j]])
                assert row.status == ("matched_validation" if eligible else "no_validation_bracket")
                assert row.reference == (f"mixture_{family}_for_{target}" if eligible else a)
                counts["contrasts_with_intervals"] += 1
    assert len(saved) == counts["contrasts_with_intervals"]
    return dict(counts)


def main():
    math_doc = "docs/math_dev/math_correction.md"
    file = Path(math_doc)
    assert sha(file) == read(DATA / "end_to_end/specification.json")["inputs"][math_doc]
    config = read(DATA / "mempool_pilot/2026-07-19/phase7_5/configuration.json")
    assert config["horizon"] == 5 and config["transaction_gas"] == 21000
    assert config["fixed_tip_test"]["market"] == "student"
    seq = read(DATA / "distributional_bellman/selection.json")["winner"]
    assert (seq["name"], seq["k"]) == ("combination_64_price", 64)
    official = read(OUT / "forecast/forecast_replay.json")
    assert official["complete"]
    old_dir = Path(__file__).resolve().parents[1] / "end_to_end"
    check_files({old_dir / key: val for key, val in official["policy_sources"].items()})
    model = read(OUT / "calibrated/fit.json")
    assert set(model["training"]) == {f"train_{day}.parquet" for day in TRAIN}
    check_files({OUT / "calibrated" / k: v for k, v in model["training"].items()})
    protocol = Path("docs/math_dev/protocollo_benchmark_laurent.md")
    assert sha(protocol) == model["protocol_sha256"]
    episodes = pd.read_parquet(COHORT / "episodes.parquet")
    assert not episodes.parent_height.duplicated().any()
    assert set(episodes.loc[episodes.split.eq("train"), "day"]) == set(TRAIN)
    assert set(episodes.loc[episodes.split.eq("validation"), "day"]) == {DAYS[0]}
    assert set(episodes.loc[episodes.split.eq("test"), "day"]) == set(DAYS[1:])
    assert set(episodes.split) == {"train", "validation", "test"}
    market = pd.read_parquet(
        COHORT / "blocks.parquet", columns=["parent_height", "base_wei", "cutoff_ms"]
    ).set_index("parent_height")
    results = dict(
        math_sha256=sha(file),
        protocol_sha256=sha(protocol),
        fit_sha256=sha(OUT / "calibrated/fit.json"),
        calibration_fit=factual_fit(model),
        training_days=list(TRAIN),
        policy_replay_days=list(DAYS),
        recovered_sequence=seq["name"],
        stages={},
        quotes=check_quotes(episodes, model, int(config["M_wei"])),
    )
    grouped = {}
    for stage in ("pilot", "validation", "test"):
        role = "validation" if stage == "pilot" else stage
        h = episodes.loc[episodes.split.eq(role), "parent_height"].sort_values().to_numpy()
        grouped[stage], results["stages"][stage] = account(
            stage, h[:32] if stage == "pilot" else h, market, config["penalties_wei"]
        )
    selection = read(OUT / "metrics/validation_matching.json")
    assert selection["validation_sha256"] == results["stages"]["validation"]["episode_sha256"]
    results["matching"] = selections(selection["rules"], grouped["validation"], grouped["test"])
    results["scope"] = (
        "Conditional execution-law accounting and forecast inversion. Historical causal effects "
        "and private transactions are unobservable. Day bootstrap has only two test clusters."
    )
    tmp = OUT / "verification.tmp"
    tmp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    tmp.replace(OUT / "verification.json")
    print(json.dumps(results["matching"]), flush=True)


if __name__ == "__main__":
    main()
