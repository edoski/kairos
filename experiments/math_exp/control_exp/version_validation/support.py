"""Chronological support of the fixed July policy actions, evaluated on later origins."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..end_to_end.cohort import DAYS
from ..end_to_end.execution import AGE_EDGES
from .history_sources import rpc_inputs

BASE = Path("outputs/control_exp")
OUT = BASE / "version_validation/support"
HIST = BASE / "e2e_validation/histories"
ARMS = ["base", "rolling_p50", "rise_3_30m", "rise_10_100m", "rise_30_300m"]
CAUSES = ["old", "new", "other", "cancel", "none"]
COMMON = ["action", "active_slot", "visible_versions", "age_band", "expensive", "full", "wide_cap"]
EXACT = COMMON + ["prev_q_wei", "q_wei"]
NEAR = COMMON + ["prev_band", "bid_band", "delta_band", "pct_band"]


def covariates(frame, blocks, median):
    p = blocks.loc[frame.parent_height]
    frame["expensive"] = p.base_wei.to_numpy() >= median
    frame["full"] = p.x.to_numpy() >= 1
    frame["age_band"] = np.searchsorted(AGE_EDGES, frame.age_ms.to_numpy(), side="right")
    prev, q = (frame[k].to_numpy(dtype="int64") for k in ("prev_q_wei", "q_wei"))
    delta = np.where(frame.action.eq("raise"), q - prev, 0)
    pct = np.divide(100.0 * delta, prev, out=np.zeros(len(q)), where=prev > 0)
    frame["delta_wei"] = delta
    frame["pct_band"] = np.where(
        (prev == 0) & (delta > 0),
        7,
        np.where(delta > 0, np.searchsorted([10, 25, 50, 100, 200], pct) + 1, 0),
    )
    for key, values in [("prev_band", prev), ("bid_band", q), ("delta_band", delta)]:
        frame[key] = np.where(
            values <= 0,
            np.minimum(values, 0) - 2,
            np.floor(np.log(np.maximum(values, 1)) / np.log(1.25)),
        ).astype(int)
    return frame


def replay_actions(root, blocks, split):
    path = root / BASE / "full_control" / split / "origins.parquet"
    data = pd.read_parquet(path, filters=[("policy", "in", ARMS), ("evaluator", "==", "history")])
    if (
        data.duplicated(["origin", "policy"]).any()
        or data.groupby("origin").size().ne(len(ARMS)).any()
    ):
        raise ValueError("Incomplete frozen actions")
    parts = []
    q = data[[f"q_{j}" for j in range(1, 6)]].to_numpy(dtype="int64")
    live = np.ones(len(data))
    versions = np.zeros(len(data), int)
    previous_distinct = np.full(len(data), -1)
    origin = data.origin.to_numpy()
    start = origin + data.submit_step.to_numpy() - 1
    for j in range(5):
        h = origin + j
        active = q[:, j] >= 0
        prev = q[:, j - 1] if j else np.full(len(data), -1)
        fresh = active & (prev < 0)
        bump = (prev >= 0) & (q[:, j] > prev)
        versions += fresh | bump
        previous_distinct = np.where(bump, prev, previous_distinct)
        old = np.where(versions > 1, previous_distinct, prev)
        action = np.select(
            [fresh, bump, versions > 1], ["fresh", "raise", "post_hold"], default="hold"
        )
        support = data[f"support_{j + 1}"].to_numpy()
        piece = pd.DataFrame(
            dict(
                day=data.day,
                policy=data.policy,
                origin=origin,
                parent_height=h,
                slot=j + 1,
                active_slot=h - start + 1,
                action=action,
                visible_versions=versions.copy(),
                prev_q_wei=old,
                q_wei=q[:, j],
                wide_cap=True,
                age_ms=blocks.loc[h, "cutoff_ms"].to_numpy()
                - blocks.loc[start, "cutoff_ms"].to_numpy(),
                reached=live.copy(),
                legacy_supported=support,
            )
        )
        parts.append(piece[active])
        live -= data[f"inc_{j + 1}"].to_numpy()
    out = pd.concat(parts, ignore_index=True)
    for key, expected, observed in [
        ("attempt", data.attempt_mass.sum(), out.reached.sum()),
        (
            "unsupported",
            data.unsupported_attempt_mass.sum(),
            out.loc[~out.legacy_supported, "reached"].sum(),
        ),
    ]:
        if not np.isclose(expected, observed, rtol=1e-12):
            raise ValueError(f"Legacy {key} mass disagreement")
    return out


def factual(root, blocks, days, risk_path):
    # Fresh landmarks proxy a submit already chosen at its parent. The transaction's
    # fee is measured upon first observation, before the next block. No block label is a covariate.
    data = pd.read_parquet(
        root / HIST / "landmarks.parquet",
        filters=[
            ("day", "in", list(days)),
            ("wide_cap", "==", True),
            ("common_economic_origin", "==", True),
            ("prior_alternatives", "==", 0),
        ],
    )
    history_dir = risk_path.parent
    versions = pd.read_parquet(
        history_dir / "versions.parquet",
        columns=["group", "tx_hash", "rank", "observed_ms"],
        filters=[("rank", "in", [1, 2])],
    )
    first = versions[versions["rank"].eq(1)].set_index("group")
    second = versions[versions["rank"].eq(2)].set_index("group").observed_ms
    observed_at = np.maximum(
        blocks.loc[data.parent_height, "cutoff_ms"].to_numpy(), data.observed_ms.to_numpy("int64")
    )
    single_at_cut = (
        data.group.map(first.tx_hash).isna() | data.tx_hash.eq(data.group.map(first.tx_hash))
    ) & (data.group.map(second).isna() | (data.group.map(second) > observed_at))
    data = data[single_at_cut].copy()
    multi_ep = pd.read_parquet(
        history_dir / "episodes.parquet",
        columns=["group", "winner_hash", "winner_basis", "winner_height"],
    )
    multi_ep = multi_ep[multi_ep.winner_basis.isin(["roster", "receipt"])].set_index("group")
    times = blocks.cutoff_ms.to_numpy()
    start = (
        np.searchsorted(times, data.group_first_seen_ms.to_numpy(dtype="int64"), side="right") - 1
    )
    if np.any(start < 0):
        raise ValueError("Unaligned landmark start")
    data["active_slot"] = data.parent_height.to_numpy() - blocks.index.to_numpy()[start] + 1
    data["action"] = np.where(data.population.eq("fresh"), "fresh", "hold")
    data["prev_q_wei"] = np.where(data.population.eq("fresh"), -1, data.q_wei)
    data["visible_versions"] = 1
    data["first_day"] = pd.to_datetime(
        data.group_first_seen_ms.to_numpy(dtype="int64"), utc=True, unit="ms"
    ).strftime("%Y-%m-%d")
    data["weak_label"] = np.select([data.y.eq(1), data.y.eq(0)], ["new", "none"], default="unknown")
    # A complete roster establishes absence of this hash. Canonical verification of
    # a subsequent nonce spend also rules out an earlier inclusion of this hash.
    # Resolve hash identities across UTC boundaries against every validated roster,
    # including the six extra pilot headers which are absent from the legacy block flag.
    rosters, _, _, _ = rpc_inputs(DAYS, blocks, root=root)
    observed = set(data.tx_hash)
    mined = {tx: h for h, roster in rosters.items() for tx in roster.intersection(observed)}
    events = data.loc[data.tx_hash.isin(mined), ["group", "tx_hash"]].drop_duplicates()
    events["confirmed_height"] = events.tx_hash.map(mined)
    if events.duplicated("group").any():
        raise ValueError("Conflicting canonical nonce spends")
    spent = events.set_index("group")
    win = data.group.map(spent.confirmed_height).fillna(0).to_numpy()
    other_source = data.group.map(multi_ep.winner_height).notna().to_numpy()
    revised = data.group.map(multi_ep.winner_height).fillna(0).to_numpy()
    if np.any(other_source & (win > 0) & (win != revised)):
        raise ValueError("Canonical heights disagree across inventories")
    win = np.where(other_source, revised, win)
    winner_hash = data.group.map(spent.tx_hash).where(
        ~other_source, data.group.map(multi_ep.winner_hash)
    )
    own = data.tx_hash.eq(winner_hash).fillna(False).to_numpy(dtype=bool)
    child = data.parent_height.to_numpy() + 1
    complete = np.isin(child, list(rosters)) | blocks.loc[child, "tx_count"].eq(0).to_numpy()
    data["outcome"] = np.select(
        [(win == child) & own, (win == child) & ~own, win > child, complete],
        ["new", "other", "none", "none"],
        default="unknown",
    )
    prior_spend = (win > 0) & (win < child)
    if (~data.loc[data.action.eq("fresh"), "active_slot"].eq(1)).any():
        raise ValueError("Fresh landmark off its original opportunity")
    data["weak_proof_until_day"] = blocks.loc[child, "day"].to_numpy()
    data["proof_until_day"] = blocks.loc[child, "day"].to_numpy()
    # Keep the canonical label inside the chronological fit cutoff even for a later mined nonce.
    later = (win > child) & ~complete
    data.loc[later, "proof_until_day"] = blocks.loc[win[later], "day"].to_numpy()
    data = data[data.active_slot.between(1, 5) & ~prior_spend].copy()
    data["lag_sensitivity_only"] = False
    multi = pd.read_parquet(risk_path, filters=[("day", "in", list(days))])
    multi = multi[
        multi.eligible & multi.wide_cap & multi.same_transfer & multi.common_origin
    ].copy()
    prev_cutoff = blocks.loc[multi.parent_height - 1, "cutoff_ms"].to_numpy()
    good = (multi.prev_seen_ms <= prev_cutoff) & (
        (multi.action == "hold")
        | ((multi.new_versions_since_previous_cutoff == 1) & (multi.new_seen_ms > prev_cutoff))
    )
    lag_bump = (
        (multi.action == "raise")
        & (multi.slot == 2)
        & (multi.visible_versions == 2)
        & (multi.new_versions_since_previous_cutoff == 2)
        & multi.first_lag_ms.between(1, 1000)
        & (multi.new_seen_ms > multi.prev_seen_ms)
    )
    multi["lag_sensitivity_only"] = ~good & lag_bump
    multi = multi[good | lag_bump].copy()
    multi["active_slot"] = multi.slot
    multi["action"] = multi.action.map({"raise": "raise", "hold": "post_hold"})
    multi["outcome"] = multi.outcome1_strict
    multi["weak_label"] = multi.outcome1
    # Spending evidence can arrive beyond the fitting prefix. Administrative deadline
    # labels are assigned only within the day. A later canonical spend needs its own date.
    multi["proof_until_day"] = blocks.loc[multi.parent_height + 1, "day"].to_numpy()
    later = multi.winner_height.fillna(0).gt(multi.parent_height + 1) & multi.outcome.eq("none")
    empty = blocks.loc[multi.parent_height + 1, "tx_count"].eq(0).to_numpy()
    later &= ~empty
    multi.loc[later, "proof_until_day"] = blocks.loc[
        multi.loc[later, "winner_height"], "day"
    ].to_numpy()
    multi["weak_proof_until_day"] = blocks.loc[multi.parent_height + 1, "day"].to_numpy()
    later = multi.winner_height.gt(multi.parent_height + 1) & multi.weak_label.eq("none") & ~empty
    multi.loc[later, "weak_proof_until_day"] = blocks.loc[
        multi.loc[later, "winner_height"], "day"
    ].to_numpy()
    fields = [
        "day",
        "first_day",
        "group",
        "parent_height",
        "age_ms",
        "action",
        "active_slot",
        "wide_cap",
        "visible_versions",
        "prev_q_wei",
        "q_wei",
        "outcome",
        "weak_label",
        "proof_until_day",
        "weak_proof_until_day",
        "lag_sensitivity_only",
    ]
    facts = pd.concat([data[fields], multi[fields]], ignore_index=True)
    facts["target"] = np.where(facts.action.isin(["fresh", "hold"]), "own_hash", "nonce_winner")
    if not set(facts.outcome.unique()).issubset({*CAUSES, "unknown"}):
        raise ValueError(f"Unexpected one-block outcome {facts.outcome.unique()}")
    first_day = facts.groupby("group").first_day.transform("min")
    return (
        facts[(first_day >= DAYS[-2]) == (facts.day >= DAYS[-2])]
        .sort_values(["day", "parent_height", "group"], kind="stable")
        .reset_index(drop=True)
    )


def fit_cells(train, id_col, through):
    # Membership in a cell only uses covariates. Keep the first row before looking
    # at its outcome so frequently sampled or readily resolved nonces do not dominate.
    t = train[train.day <= through].drop_duplicates([id_col, "group"]).copy()
    t.loc[t.proof_until_day > through, "outcome"] = "unknown"
    cell = t.groupby(id_col, sort=False)
    counts = cell.size().rename("n").to_frame()
    known = t[t.outcome.ne("unknown")]
    for name in ["day", "parent_height"]:
        counts["days" if name == "day" else "parents"] = known.groupby(id_col)[name].nunique()
    by_cause = pd.crosstab(known[id_col], known.outcome).reindex(columns=CAUSES, fill_value=0)
    counts = counts.join(by_cause).fillna(0).astype("int64")
    counts["known"] = counts[CAUSES].sum(axis=1)
    counts["supported"] = (counts.known >= 20) & (counts.days >= 2) & (counts.parents >= 5)
    if (counts.known > counts.n).any():
        raise ValueError("Excess known mass")
    return counts


def calibrate(test, counts, level, through):
    t = test.drop_duplicates([level, "group"]).join(counts, on=level)
    t["supported"] = t.supported.eq(True)
    rows = []
    for (day, action, usable), g in t.groupby(["day", "action", "supported"]):
        r = dict(
            through=through,
            definition=level,
            day=day,
            action=action,
            supported=usable,
            landmarks=len(g),
            episodes=g.group.nunique(),
            known=g.outcome.ne("unknown").sum(),
            weak_known=g.weak_label.ne("unknown").sum(),
        )
        known = g.outcome.ne("unknown")
        single = action in ("fresh", "hold")
        y = g.outcome.eq("new") if single else g.outcome.isin(["new", "old", "other", "cancel"])
        r["observed_low"] = y.mean()
        r["observed_high"] = (y | ~known).mean()
        r["observed_known"] = y[known].mean()
        if usable:
            events = g.new if single else g.known - g.none
            p = events / g.known
            r["predicted_conditional_resolved_fit"] = p.mean()
            r["prediction_low_fit"] = (events / g.n).mean()
            r["prediction_high_fit"] = ((events + g.n - g.known) / g.n).mean()
            r["brier_known"] = ((y[known].astype(float) - p[known]) ** 2).mean()
            clip = np.clip(p[known], 1e-12, 1 - 1e-12)
            r["logloss_known"] = (
                -np.where(y[known], np.log(clip), np.log1p(-clip)).mean() if known.any() else np.nan
            )
            r["obs_minus_predicted_known"] = r["observed_known"] - p[known].mean()
            for cause in CAUSES:
                r[cause + "_observed_known"] = g.loc[known, "outcome"].eq(cause).mean()
                r[cause + "_predicted_known"] = (g.loc[known, cause] / g.loc[known, "known"]).mean()
        rows.append(r)
    return rows


def action_summary(queries, counts, level, through, final):
    g = queries.join(counts[["n", "supported"]], on=level)
    reach = g.reached
    g["observed_mass"] = reach.where(g.n.gt(0), 0)
    g["covered_mass"] = reach.where(g.supported.eq(True), 0)
    g["legacy_mass"] = reach.where(g.legacy_supported, 0)
    g["covered_from_legacy_unsupported"] = g.covered_mass.where(~g.legacy_supported, 0)
    entries = []
    # Each facet partitions exactly the same attempt mass.
    for key in [
        "all",
        "action",
        "slot",
        "active_slot",
        "age_band",
        "prev_band",
        "bid_band",
        "delta_band",
        "pct_band",
        "expensive",
        "full",
        "wide_cap",
        "visible_versions",
        "day",
    ]:
        keys = ["policy"] if key == "all" else ["policy", key]
        table = (
            g.groupby(keys, observed=True)[
                [
                    "reached",
                    "observed_mass",
                    "covered_mass",
                    "legacy_mass",
                    "covered_from_legacy_unsupported",
                ]
            ]
            .sum()
            .reset_index()
        )
        table["stratum"] = "all" if key == "all" else table.pop(key).astype(str)
        table["dimension"] = key
        entries.append(table)
    stats = pd.concat(entries, ignore_index=True).assign(through=through, definition=level)
    if final:
        for col in counts:
            v = g[level].map(counts[col])
            queries[level + "_" + col] = (
                v.eq(True) if col == "supported" else v.fillna(0).astype(int)
            )
    return stats


def aliasing(root, actions, blocks, median, dst):
    from ..e2e_validation.survival import SHAPE, cell_indices

    surface = (
        pd.read_parquet(root / BASE / "e2e_validation/survival/surface.parquet")
        .history.to_numpy()
        .reshape(SHAPE)
    )
    bumps = actions.loc[actions.action.eq("raise")].copy()
    start = blocks.loc[bumps.parent_height - bumps.active_slot + 1]
    for name, q in [("old", bumps.prev_q_wei), ("new", bumps.q_wei)]:
        idx = cell_indices(
            bumps.active_slot,
            0,
            True,
            q.to_numpy(),
            False,
            start.base_wei.to_numpy(),
            start.x.to_numpy(),
            median,
        )
        bumps[name + "_hazard"] = surface[tuple(idx)]
    same = bumps.old_hazard == bumps.new_hazard
    bumps["same_hazard_mass"] = bumps.reached.where(same, 0)
    # Material here means at least +25%, or any positive move from a zero quote.
    material = bumps.q_wei >= 1.25 * bumps.prev_q_wei
    bumps["material_mass"] = bumps.reached.where(material, 0)
    bumps["same_hazard_material_mass"] = bumps.reached.where(material & same, 0)
    bumps.groupby(["policy", "slot", "prev_q_wei", "q_wei"]).agg(
        paths=("origin", "size"),
        attempted_mass=("reached", "sum"),
        same_hazard_mass=("same_hazard_mass", "sum"),
        material_mass=("material_mass", "sum"),
        same_hazard_material_mass=("same_hazard_material_mass", "sum"),
    ).to_csv(dst / "hazard_aliasing.csv")


def include_mixture(table, match, dimensions):
    members = table[table.policy.isin([match["left"], match["right"]])].copy()
    w = np.where(members.policy.eq(match["left"]), 1 - match["weight"], match["weight"])
    sums = [
        "reached",
        "observed_mass",
        "covered_mass",
        "legacy_mass",
        "covered_from_legacy_unsupported",
    ]
    members[sums] = members[sums].mul(w, axis=0)
    mixed = (
        members.groupby(dimensions, observed=True, dropna=False)[sums]
        .sum()
        .reset_index()
        .assign(policy="ramp_mix")
    )
    return pd.concat([table, mixed], ignore_index=True)


def plot(curve, dst):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey="row", layout="constrained")
    styles = [
        ("base", "Bellman MLP", "#333333", "-"),
        ("rise_30_300m", "Rampa 30–300 M", "#bc5a28", "--"),
        ("ramp_mix", "Miscela congelata", "#188778", "-."),
        ("rolling_p50", "Rolling + P50", "#326cb3", "-"),
    ]
    for col, (level, title) in enumerate(
        [("exact", "Prezzi esatti"), ("near", "Vicinanza predefinita")]
    ):
        top, bottom = axes[:, col]
        for arm, name, color, line in styles:
            part = curve[
                (curve.policy == arm) & (curve.definition == level) & (curve.dimension == "all")
            ].sort_values("through")
            x = part.through.str[-2:].astype(int)
            top.plot(x, part.observed_share * 100, color=color, ls=line, label=name)
            bottom.plot(x, part.covered_share * 100, color=color, ls=line)
        top.set_title(title)
        top.set_ylim(0, 105)
        bottom.set_ylim(-0.12, max(3, 110 * curve.covered_share[curve.dimension.eq("all")].max()))
        bottom.set_xlabel("Ultimo giorno di fit · luglio 2026")
        for ax in (top, bottom):
            ax.set_xticks([6, 8, 10, 12, 14, 16, 18, 19])
            ax.grid(alpha=0.22)
        bottom.text(
            0.02, 0.84, "Bellman, rampa e miscela a zero", transform=bottom.transAxes, fontsize=9
        )
    axes[0, 0].set_ylabel("Con almeno un episodio (%)")
    axes[1, 0].set_ylabel("Sopra soglia di supporto (%)")
    fig.suptitle("Massa attesa dei tentativi sul replay del 20–21 luglio", fontsize=13)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False
    )
    fig.savefig(dst, dpi=170)
    plt.close(fig)


def run(root, pilot=False, risk_path=None):
    dst = root / OUT / ("pilot" if pilot else "")
    dst.mkdir(parents=True, exist_ok=True)
    split, fit_days = ("validation", DAYS[:1]) if pilot else ("test", DAYS[:-2])
    evaluation = [DAYS[-3]] if pilot else list(DAYS[-2:])
    days = (*fit_days, *evaluation)
    blocks = pd.read_parquet(
        root / BASE / "end_to_end/cohort/blocks.parquet",
        filters=[("day", "in", list(DAYS))],
        columns=["parent_height", "day", "cutoff_ms", "base_wei", "x", "tx_count", "timestamp"],
    ).set_index("parent_height")
    median = json.loads((root / BASE / "e2e_validation/survival/selection.json").read_text())[
        "train_median"
    ]
    match = next(
        r
        for r in json.loads((root / BASE / "full_control/validation/matching.json").read_text())
        if r["candidate"] == "base" and r["comparator"] == "rise_30_300m"
    )
    actions = covariates(replay_actions(root, blocks, split), blocks, median)
    facts = covariates(
        factual(
            root,
            blocks,
            days,
            risk_path or root / BASE / "version_validation/histories/risk.parquet",
        ),
        blocks,
        median,
    )
    # Keep one integer cell dictionary for donors and requested actions. Later rows only
    # name covariate tuples. Their outcomes cannot affect fitting or the match geometry.
    for name, keys in [("exact", EXACT), ("near", NEAR)]:
        index = (
            pd.concat([facts[keys], actions[keys]], ignore_index=True)
            .groupby(keys, sort=False, dropna=False)
            .ngroup()
            .to_numpy()
        )
        facts[name], actions[name] = index[: len(facts)], index[len(facts) :]
    relaxed = facts[facts.day.isin(fit_days)]
    facts = facts[~facts.lag_sensitivity_only].copy()
    test = facts[facts.day.isin(evaluation)].copy()
    seen_in_fit = set(facts.loc[facts.day.isin(fit_days), "group"])
    test = test[~test.group.isin(seen_in_fit)]
    train = facts[facts.day.isin(fit_days)]
    if set(train.group) & set(test.group):
        raise ValueError("Nonce crossed the temporal partition")
    curves, calibration, inventories = [], [], []
    lag_rows, weak_curves = [], []
    for through in fit_days:
        t = train[train.day <= through]
        bumps = t[t.action.eq("raise")]
        verified = bumps[bumps.outcome.ne("unknown") & bumps.proof_until_day.le(through)]
        inventories.append(
            dict(
                through=through,
                fit_days=fit_days.index(through) + 1,
                rows=len(t),
                episodes=t.group.nunique(),
                distinct_sender_nonce=t.group.nunique(),
                distinct_numeric_nonce=t.group.str.rsplit(":", n=1).str[-1].nunique(),
                raises=len(bumps),
                raise_episodes=bumps.group.nunique(),
                resolved_raises=len(verified),
                resolved_raise_episodes=verified.group.nunique(),
                won_by_verified_hash_episodes=verified.loc[
                    verified.outcome.isin(["old", "new", "other", "cancel"]), "group"
                ].nunique(),
            )
        )
        for level in ["exact", "near"]:
            cells = fit_cells(train, level, through)
            curves.append(action_summary(actions, cells, level, through, through == fit_days[-1]))
            calibration.extend(calibrate(test, cells, level, through))
            if through == fit_days[-1]:
                weaker = train.copy()
                use = weaker.weak_label.ne("unknown") & weaker.weak_proof_until_day.le(through)
                weaker.loc[use, "outcome"] = weaker.loc[use, "weak_label"]
                weaker.loc[use, "proof_until_day"] = weaker.loc[use, "weak_proof_until_day"]
                weak_cells = fit_cells(weaker, level, through)
                weak_stats = action_summary(actions, weak_cells, level, through, False)
                weak_curves.append(weak_stats[weak_stats.dimension.isin(["all", "action"])])
                alt = fit_cells(relaxed, level, through)
                query = actions[actions.action.eq("raise") & actions.active_slot.eq(2)].copy()
                for key in ["n", "known", "supported"]:
                    query["main_" + key] = query[level].map(cells[key]).fillna(0).astype(int)
                    query["relaxed_" + key] = query[level].map(alt[key]).fillna(0).astype(int)
                keys = ["policy", "prev_q_wei", "q_wei", "age_band", "full", "expensive", level]
                out = (
                    query.groupby(keys, observed=True)
                    .agg(
                        attempted_mass=("reached", "sum"),
                        **{k: (k, "first") for k in query if k.startswith(("main_", "relaxed_"))},
                    )
                    .reset_index()
                )
                lag_rows.append(out.rename(columns={level: "cell"}).assign(definition=level))
    pd.concat(lag_rows, ignore_index=True).to_csv(
        dst / "first_raise_lag_sensitivity.csv", index=False
    )
    weaker = include_mixture(
        pd.concat(weak_curves), match, ["through", "definition", "dimension", "stratum"]
    )
    weaker["covered_share"] = weaker.covered_mass / weaker.reached
    weaker.to_csv(dst / "feed_aligned_support.csv", index=False)
    all_stats = include_mixture(
        pd.concat(curves, ignore_index=True),
        match,
        ["through", "definition", "dimension", "stratum"],
    )
    all_stats = all_stats.sort_values(["policy", "definition", "dimension", "stratum", "through"])
    all_stats["observed_share"] = all_stats.observed_mass / all_stats.reached
    all_stats["covered_share"] = all_stats.covered_mass / all_stats.reached
    previous = (
        all_stats.groupby(["policy", "definition", "dimension", "stratum"])
        .covered_share.shift()
        .fillna(0)
    )
    all_stats["marginal_share"] = all_stats.covered_share - previous
    if (all_stats.marginal_share < -1e-12).any():
        raise ValueError("Coverage loss under expanding chronological donors")
    all_stats["covered_from_legacy_unsupported_share"] = (
        all_stats.covered_from_legacy_unsupported / all_stats.reached
    )
    cal = pd.DataFrame(calibration)
    index_cols = ["through", "definition", "day", "action", "supported"]
    grid = pd.MultiIndex.from_product(
        [
            fit_days,
            ["exact", "near"],
            evaluation,
            ["fresh", "hold", "raise", "post_hold"],
            [False, True],
        ],
        names=index_cols,
    )
    cal = cal.set_index(index_cols).reindex(grid).reset_index()
    count_cols = ["landmarks", "episodes", "known", "weak_known"]
    cal[count_cols] = cal[count_cols].fillna(0).astype(int)
    cal["target"] = np.where(cal.action.isin(["fresh", "hold"]), "own_hash", "nonce_winner")
    for name, frame in [
        ("curve", all_stats),
        ("inventory", pd.DataFrame(inventories)),
        ("calibration", cal),
    ]:
        frame.to_csv(dst / (name + ".csv"), index=False)
    aliasing(root, actions, blocks, median, dst)
    actions.to_parquet(dst / "actions.parquet", index=False)
    # Complete joint key and exact prescribed fees identify the remaining decisions;
    # retaining the per-origin file also permits another survival weighting.
    joint = ["policy", "slot", *EXACT, "delta_wei", "pct_band", "exact_supported", "near_supported"]
    actions.groupby(joint, observed=True).agg(
        opportunities=("origin", "size"), attempted_mass=("reached", "sum")
    ).reset_index().to_parquet(dst / "action_strata.parquet", index=False)
    facts.to_parquet(dst / "factual_slots.parquet", index=False)
    if not pilot:
        plot(all_stats, dst / "supporto.png")
    return dst


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    print(run(args.root, args.pilot))
