"""Development audit of the frozen price-stratified sequential law; no policy fitting."""

import json
import pickle
import time

import numpy as np
import pandas as pd
import torch

from ..paper_ml_features import future_fullness
from ..paper_ml_paths import fee_paths
from ..paper_timing_cohort import paper_origins
from . import combination, sequential
from .capacity import OUTPUT, peak_rss_bytes
from .research_data import cached_features, development_blocks, encoder_fit, features
from .tree import next_price

DEST = OUTPUT.parent / "distributional_refinement/audit"
AUX = {
    2: "tail_slope",
    3: "forecast_sd",
    4: "fullness_sd12",
    5: "log_base_change4",
    6: "parent_fullness",
    7: "tail_curvature",
}


def joint_audit(kernel, state, obs, latest, groups, horizon, joint):
    """Proper joint Brier and marginal CDF diagnostics under the *fixed* origin kernel."""
    size, bins, _ = joint.shape
    marks = np.minimum((obs * bins / 2).astype(int), bins - 1)
    qi = joint[state, marks, latest]
    joint_brier = 1 - 2 * qi + np.square(joint).sum(axis=(1, 2))[state]
    full = 2 * kernel["used"] / kernel["limit"]
    law = joint.sum(axis=2)
    mu = (law @ full)[state]
    cdf = law.cumsum(axis=1)
    q = law[:, full <= 1].sum(axis=1)[state]
    low = (cdf >= 0.05).argmax(axis=1)[state]
    high = (cdf >= 0.95).argmax(axis=1)[state]
    mass90 = cdf[state, high] - np.where(low == 0, 0, cdf[state, np.maximum(low - 1, 0)])
    qbin = np.minimum((q * 10).astype(int), 9)
    threshold = obs <= 1
    grid = (np.arange(40) + 0.5) / 20
    crps = np.zeros(len(obs))
    for t in grid:
        crps += 0.05 * np.square(law[:, full <= t].sum(axis=1)[state] - (obs <= t))
    # Successor-state coarse event whose one-step joint dependence is easy to interpret.
    low_state = np.arange(size) < size // 2
    event = (marks < bins // 2) & low_state[latest]
    q_joint = joint[:, : bins // 2, :][:, :, low_state].sum(axis=(1, 2))[state]
    q_independent = (law[:, : bins // 2].sum(axis=1) * joint[:, :, low_state].sum(axis=(1, 2)))[
        state
    ]
    records, reliability = [], []
    for label, ix in groups.items():
        if not ix.any():
            continue
        for k in range(10):
            keep = ix & (qbin == k)
            if keep.any():
                reliability.append(
                    dict(
                        group=label,
                        horizon=horizon,
                        decile=k,
                        n=int(keep.sum()),
                        prob=q[keep].mean(),
                        obs=threshold[keep].mean(),
                    )
                )
        records.append(
            dict(
                group=label,
                horizon=horizon,
                n=int(ix.sum()),
                predicted_mean=mu[ix].mean(),
                observed_mean=obs[ix].mean(),
                bias=(mu[ix] - obs[ix]).mean(),
                rmse=np.sqrt(np.square(mu[ix] - obs[ix]).mean()),
                crps=crps[ix].mean(),
                predicted_mass90=mass90[ix].mean(),
                raw_coverage90=((full[low] <= obs) & (obs <= full[high]))[ix].mean(),
                bin_coverage90=((low <= marks) & (marks <= high))[ix].mean(),
                target_brier=np.square(q - threshold)[ix].mean(),
                target_bias=(q - threshold)[ix].mean(),
                joint_brier=joint_brier[ix].mean(),
                unseen_joint=(qi[ix] == 0).mean(),
                joint_event_bias=(q_joint - event)[ix].mean(),
                joint_event_brier=np.square(q_joint - event)[ix].mean(),
                independent_event_brier=np.square(q_independent - event)[ix].mean(),
            )
        )
    return records, reliability


def omitted_information(tx, vx, ts, vs, ty, vy, tf, vf, conditional_means, dates):
    """Fit residual contrasts within training states and score on validation."""
    auxiliaries = [(name, tx[:, j], vx[:, j]) for j, name in AUX.items()] + [
        ("known_price", tf, vf)
    ]
    records = []
    # Comparing a split to its unsplit direct empirical mean isolates the extra information,
    # even at long horizons where propagation under the fitted chain itself can be biased.
    base_n = np.bincount(ts, minlength=len(conditional_means))
    base = np.stack(
        [np.bincount(ts, weights=y, minlength=len(base_n)) / base_n for y in ty.T], axis=1
    )
    for name, a, b in auxiliaries:
        cut = np.quantile(a, [1 / 3, 2 / 3])
        cell = ts * 3 + np.searchsorted(cut, a)
        n = np.bincount(cell, minlength=3 * len(base_n))
        hold = vs * 3 + np.searchsorted(cut, b)
        # Fifty virtual observations of the direct state mean preserve unsupported cells.
        means = np.stack(
            [
                (np.bincount(cell, weights=y, minlength=len(n)) + 50 * base[:, h].repeat(3))
                / (n + 50)
                for h, y in enumerate(ty.T)
            ],
            axis=1,
        )
        correction = means[hold] - base[vs]
        loss0 = np.square(base[vs] - vy)
        delta = np.square(base[vs] + correction - vy) - loss0
        for h in range(4):
            daily = pd.Series(delta[:, h]).groupby(dates).mean()
            records.append(
                dict(
                    variable=name,
                    horizon=h + 1,
                    n=len(vs),
                    training_p33=cut[0],
                    training_p67=cut[1],
                    min_cell_n_seen=n[hold].min(),
                    observed_baseline_mse=loss0[:, h].mean(),
                    delta_mse=delta[:, h].mean(),
                    days_lower_mse=int((daily < 0).sum()),
                    days=len(daily),
                    mean_abs_shift=np.abs(correction[:, h]).mean(),
                    chain_mse=np.square(conditional_means[vs, h] - vy[:, h]).mean(),
                )
            )
    return records


def decision_audit(kernel, states, selected, fees, live_groups, archived):
    """Counterfactual cost of continuing once and then following the same adapted policy."""
    waits, bound = sequential.policy_tables(kernel)
    exact = sequential.integer_wait(kernel)
    margins = np.empty((len(selected), 4))
    stop = np.empty_like(margins, dtype=bool)
    for d in range(4):
        s = states[selected + d]
        b, k = fees[:, d], 5 - d
        approx = b * waits[k - 1][s]
        near = np.flatnonzero(np.abs(approx - b) <= sum(bound**j for j in range(k - 1)) + b * 1e-12)
        for i in near:
            approx[i] = exact(k, int(b[i]))[s[i]]
        margins[:, d] = approx - b
        stop[:, d] = b <= approx + 16 * np.finfo(float).eps * np.maximum(b, approx)
    offsets = np.where(stop.any(axis=1), stop.argmax(axis=1) + 1, 5)
    np.testing.assert_array_equal(offsets, archived.offset)
    root = fees[:, 0] + np.minimum(margins[:, 0], 0)
    np.testing.assert_allclose(root, archived.expected_wei, atol=1e-5, rtol=2e-13)
    paid = fees[np.arange(len(selected)), offsets - 1]
    suffix_fee = fees[:, -1].copy()
    records = []
    for d in reversed(range(4)):
        reached = offsets >= d + 1
        margin = margins[:, d]
        gap = suffix_fee - fees[:, d]
        # The counterfactual resumes the same policy after the forced alternative action.
        send = stop[:, d]
        error = (send & (gap < 0)) | (~send & (gap > 0))
        regret = np.where(error, np.abs(gap), 0)
        magnitude = np.abs(margin / fees[:, d])
        buckets = {
            "all": np.ones(len(selected), dtype=bool),
            "lt5bp": magnitude < 0.0005,
            "5to20bp": (magnitude >= 0.0005) & (magnitude < 0.002),
            "20to100bp": (magnitude >= 0.002) & (magnitude < 0.01),
            "ge100bp": magnitude >= 0.01,
        }
        groups = {**buckets, **live_groups}
        for label, mask in groups.items():
            ix = reached & mask
            if ix.any():
                records.append(
                    dict(
                        group=label,
                        opportunity=d + 1,
                        n=int(ix.sum()),
                        stops=int(send[ix].sum()),
                        predicted_wait_minus_stop=margin[ix].mean(),
                        realized_wait_minus_stop=gap[ix].mean(),
                        hindsight_error=error[ix].mean(),
                        early_stop_share=(send & (gap < 0))[ix].mean(),
                        costly_wait_share=(~send & (gap > 0))[ix].mean(),
                        early_stop_loss_per_visit=np.where(send & (gap < 0), -gap, 0)[ix].mean(),
                        costly_wait_loss_per_visit=np.where(~send & (gap > 0), gap, 0)[ix].mean(),
                        loss_per_visit=regret[ix].mean(),
                        loss_if_error=regret[ix].sum() / max(1, error[ix].sum()),
                        expected_root_wei=root[ix].mean(),
                        paid_root_wei=paid[ix].mean(),
                    )
                )
        suffix_fee = np.where(send, fees[:, d], suffix_fee)
    np.testing.assert_array_equal(suffix_fee, paid)
    return records


def main():
    if (DEST.parent / "selection.json").exists():
        raise FileExistsError("This audit belongs to the frozen refinement")
    started = time.monotonic()
    torch.set_num_threads(1)
    blocks = development_blocks()
    train, val = [paper_origins(blocks, r) for r in ("training", "validation")]
    tx, vx = [cached_features(blocks, r) for r in ("training", "validation")]
    vx = np.vstack((vx, features(blocks, np.array([val[-1] + 4]), encoder_fit("original"))))
    train_tail = features(blocks, train[-1] + np.arange(2, 5), encoder_fit("original"))
    assert len(tx) == len(train) + 1 and len(vx) == len(val) + 4
    ty, vy = [future_fullness(blocks, r) for r in (train, val)]
    fee = fee_paths(blocks, val)
    tf = combination.immediate(blocks, train)
    np.testing.assert_array_equal(combination.immediate(blocks, val), fee[:, 0])
    with (OUTPUT / "combination_64_price.pkl").open("rb") as f:
        model = pickle.load(f)
    archive = pd.read_parquet(OUTPUT / "combination_64_price_validation.parquet")
    np.testing.assert_array_equal(archive.parent_height, blocks.block_number.to_numpy()[val])
    tc, vc = [np.searchsorted(model["price_cuts"], x) for x in (tf, fee)]
    p95, p99 = np.quantile(tf, [0.95, 0.99])
    dates = pd.to_datetime(blocks.timestamp.to_numpy()[val], unit="s", utc=True).floor("D")
    dates_train = (
        pd.to_datetime(blocks.timestamp.to_numpy()[train], unit="s", utc=True)
        .strftime("%Y-%m")
        .to_numpy()
    )
    tables = {
        k: []
        for k in ("forecasts", "reliability", "support", "history", "decisions", "drift", "header")
    }
    for band, kernel in enumerate(model["kernels"]):
        tmask = tc == band
        sel = np.flatnonzero(vc[:, 0] == band)
        ts, vs = [sequential.states(x[:, :2], kernel["cuts1"], kernel["cuts2"]) for x in (tx, vx)]
        train_states = np.r_[
            ts, sequential.states(train_tail[:, :2], kernel["cuts1"], kernel["cuts2"])
        ]
        s = vs[sel]
        counts = kernel["counts"]
        p = kernel["prob"]
        size, bins, _ = p.shape
        np.testing.assert_allclose(p.sum(axis=(1, 2)), 1, atol=2e-14)
        np.testing.assert_array_equal(np.bincount(ts[:-1][tmask], minlength=size), counts)
        observed = np.minimum((vy[sel, 0] * bins / 2).astype(int), bins - 1)
        observed_training_count = np.rint(p[s, observed, vs[sel + 1]] * counts[s]).astype(int)
        validation_n = np.bincount(s, minlength=size)
        unique = np.count_nonzero(p, axis=(1, 2))
        for j in range(size):
            tables["support"].append(
                dict(
                    price_band=band + 1,
                    state=j,
                    n_training=int(counts[j]),
                    n_validation=int(validation_n[j]),
                    observed_joint_cells=int(unique[j]),
                    possible_joint_cells=bins * size,
                    effective_outcomes=1 / np.square(p[j]).sum(),
                )
            )
        representative = 2 * kernel["used"] / kernel["limit"]
        actual_mark = np.minimum((ty[tmask, 0] * bins / 2).astype(int), bins - 1)
        flat = (ts[:-1][tmask] * bins + actual_mark) * size + ts[1:][tmask]
        empirical = np.bincount(flat, minlength=size * bins * size).reshape(p.shape)
        np.testing.assert_array_equal(empirical, np.rint(p * counts[:, None, None]))
        proxy_child = next_price(fee[sel, 0], kernel["used"][observed], kernel["limit"][observed])
        price_error = proxy_child - fee[sel, 1]
        for m in range(bins):
            train_marks = ty[tmask, 0][actual_mark == m]
            val_marks = vy[sel, 0][observed == m]
            tables["header"].append(
                dict(
                    price_band=band + 1,
                    mark=m,
                    n_train=len(train_marks),
                    n_val=len(val_marks),
                    representative=representative[m],
                    price_bias_wei=price_error[observed == m].mean() if len(val_marks) else np.nan,
                    price_mae_wei=np.abs(price_error[observed == m]).mean()
                    if len(val_marks)
                    else np.nan,
                    mean_train=train_marks.mean(),
                    mean_val=val_marks.mean() if len(val_marks) else np.nan,
                    mae_val=np.abs(representative[m] - val_marks).mean()
                    if len(val_marks)
                    else np.nan,
                )
            )
        cuts = {"p95_plus": fee[sel, 0] >= p95, "p99_plus": fee[sel, 0] >= p99}
        groups = {
            "all": np.ones(len(s), dtype=bool),
            **cuts,
            "sparse_first_transition_count_le5": observed_training_count <= 5,
        }
        tr = p.sum(axis=1)
        joint = p.copy()
        means = []
        for h in range(4):
            same_regime = vc[sel, h] == band
            report, reliability = joint_audit(
                kernel,
                s,
                vy[sel, h],
                vs[sel + h + 1],
                {**groups, "current_price_band_changed": ~same_regime},
                h + 1,
                joint,
            )
            for k, entries in [("forecasts", report), ("reliability", reliability)]:
                tables[k].extend(dict(price_band=band + 1, **entry) for entry in entries)
            mean = joint.sum(axis=2) @ representative
            means.append(mean)
            for role, src, outcome, groups_time in [
                ("training", ts[:-1][tmask], ty[tmask, h], dates_train[tmask]),
                ("validation", s, vy[sel, h], dates[sel].strftime("%Y-%m-%d")),
            ]:
                # Marginal fullness bias and the state/mark joint event both account
                # for the changing mix of source states within a period.
                if role == "training":
                    latest = train_states[h + 1 : h + 1 + len(train)][tmask]
                else:
                    latest = vs[sel + h + 1]
                joint_obs = (outcome < 1) & (latest < size // 2)
                jp = joint[:, : bins // 2, : size // 2].sum(axis=(1, 2))[src]
                frame = pd.DataFrame(
                    dict(
                        period=groups_time,
                        predicted=mean[src],
                        observed=outcome,
                        joint_error=jp - joint_obs,
                    )
                )

                for period, group in frame.groupby("period"):
                    tables["drift"].append(
                        dict(
                            price_band=band + 1,
                            role=role,
                            horizon=h + 1,
                            period=period,
                            n=len(group),
                            bias=(group.predicted - group.observed).mean(),
                            observed=group.observed.mean(),
                            joint_event_bias=group.joint_error.mean(),
                            predicted=group.predicted.mean(),
                        )
                    )
            if h < 3:
                joint = (tr @ joint.reshape(size, -1)).reshape(p.shape)
        history = omitted_information(
            tx[:-1][tmask],
            vx[sel],
            ts[:-1][tmask],
            s,
            ty[tmask],
            vy[sel],
            tf[tmask],
            fee[sel, 0],
            np.stack(means, axis=1),
            dates[sel],
        )
        tables["history"].extend(dict(price_band=band + 1, **row) for row in history)
        decision = decision_audit(kernel, vs, sel, fee[sel], cuts, archive.iloc[sel])
        tables["decisions"].extend(dict(price_band=band + 1, **row) for row in decision)
    DEST.mkdir(parents=True, exist_ok=True)
    for key, records in tables.items():
        pd.DataFrame(records).to_csv(DEST / f"{key}.csv", index=False)
    (DEST / "run.json").write_text(
        json.dumps(
            dict(
                training_n=len(train),
                validation_n=len(val),
                validation_offsets_verified=len(val),
                training_price_p95=p95,
                training_price_p99=p99,
                seconds=time.monotonic() - started,
                peak_rss_bytes=peak_rss_bytes(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
