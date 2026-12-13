"""One-step held-out checks of the common execution scenarios at observed landmarks."""

from pathlib import Path

import numpy as np
import pandas as pd

from .replay import SCENARIOS, competing, environments

DATA = Path("outputs/control_exp")
OUT = DATA / "version_validation"
DAYS = ("2026-07-20", "2026-07-21")
CAUSES = ("old", "new", "other", "cancel", "none")


def single_hash(blocks):
    facts = pd.read_parquet(DATA / "e2e_validation/survival/predictions_test.parquet")
    # These are prospective risks of the signed hash at the original landmark.
    # A subsequent alternative is an outcome event, never an exclusion criterion.
    facts = facts[facts.prior_alternatives == 0].copy()
    assert set(facts.day) == set(DAYS)
    # The archived fields refer to the UTC-day trace. Check earlier visible
    # versions once more against the reconstructed cross-day nonce history.
    multi = pd.read_parquet(
        OUT / "histories/versions.parquet",
        columns=["group", "tx_hash", "observed_ms"],
        filters=[("group", "in", list(facts.group.unique()))],
    )
    multi = multi[multi.group.duplicated(keep=False)]
    stamps = multi.set_index("tx_hash").observed_ms
    facts["seen_by"] = facts.parent_height.map(blocks.cutoff_ms)
    fresh = facts.population.eq("fresh") & facts.tx_hash.isin(stamps.index)
    facts.loc[fresh, "seen_by"] = facts.loc[fresh, "tx_hash"].map(stamps)
    records = facts.reset_index(names="row").merge(multi, on="group", suffixes=("", "_other"))
    conflict = records.tx_hash.ne(records.tx_hash_other) & records.observed_ms.le(records.seen_by)
    facts = facts.drop(index=records.loc[conflict, "row"].unique())
    rows = []
    for pop, part in facts.groupby("population"):
        for horizon in (1, 5):
            y = part["y" if horizon == 1 else "y5"]
            p = part[f"history_{horizon}"]
            known = y.notna()
            rows.append(
                dict(
                    population=pop,
                    horizon=horizon,
                    scenarios="all" if horizon == 1 else "historical fixed hash",
                    target="same signed hash held at stated fee",
                    rows=len(part),
                    episodes=part.group.nunique(),
                    known=int(known.sum()),
                    prediction=p.mean(),
                    empirical_lower=y.sum() / len(y),
                    empirical_upper=(y.sum() + (~known).sum()) / len(y),
                    brier_resolved=((y[known] - p[known]) ** 2).mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "calibration_no_prior_rival.csv", index=False)


def forecast(risk, versions, blocks, env):
    times = blocks.cutoff_ms.to_numpy()
    cuts = blocks.index.to_numpy()
    groups = {name: grp.sort_values("observed_ms") for name, grp in versions.groupby("group")}
    rows = []
    for r in risk.itertuples():
        v = groups[r.group]
        v = v.loc[v.observed_ms <= r.cutoff_ms]
        if len(v) != r.visible_versions:
            raise ValueError("Cutoff does not recover the factual visible version set")
        # No tie-break by transaction hash supplies a chronological priority.
        if v.observed_ms.duplicated().any() or v.q_wei.isna().any():
            continue
        if not (
            v.tx_type.eq(2).all()
            and v.gas.eq(21000).all()
            and v.data_size.eq(0).all()
            and v["to"].nunique(dropna=False) == 1
            and v.value.nunique(dropna=False) == 1
        ):
            continue
        q = v.q_wei.to_numpy("int64")
        if np.any(np.diff(q) <= 0):
            continue
        born = cuts[np.searchsorted(times, v.observed_ms.to_numpy("int64"))] - r.origin_height
        born[0] = 0  # observe first signed transfer after the decision at the origin
        step = r.parent_height - r.origin_height
        assert step in range(5) and (born >= 0).all() and (born <= step).all()
        # At the origin, the proposed order was new. The historical law retains
        # that landmark; the elapsed opportunity index advances at each cutoff.
        # A separate diagnostic includes narrower caps. The next base is
        # determined by the closed parent; infeasible versions cannot enter.
        headroom = v.fee_cap.to_numpy("int64") - int(blocks.at[r.parent_height, "next_base_wei"])
        effective = np.maximum(0, np.minimum(headroom, q))
        hazard, _ = env._predict(r.origin_height, step + 1, effective, 0, True, False)
        hazard = np.where(headroom >= 0, hazard, 0)
        for scenario in SCENARIOS:
            by_version = competing(
                born[None, :], np.array([[step]]), hazard[None, None, :], scenario
            )[0, 0]
            probs = dict.fromkeys(CAUSES, 0.0)
            for h, p in zip(v.tx_hash, by_version, strict=True):
                key = "old" if h == r.prev_hash else "new" if h == r.tx_hash else "other"
                probs[key] += float(p)
            probs["none"] = 1 - by_version.sum()
            assert np.isclose(sum(probs.values()), 1) and min(probs.values()) >= -1e-14
            rows.append(
                dict(
                    group=r.group,
                    day=r.day,
                    parent=r.parent_height,
                    action=r.action,
                    wide_cap=r.wide_cap,
                    old=r.prev_hash,
                    new=r.tx_hash,
                    age_ms=r.age_ms,
                    scenario=scenario,
                    outcome=r.outcome1,
                    canonical=r.outcome1_strict,
                    **{f"p_{k}": value for k, value in probs.items()},
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "group",
            "day",
            "parent",
            "action",
            "wide_cap",
            "old",
            "new",
            "age_ms",
            "scenario",
            "outcome",
            "canonical",
            *[f"p_{c}" for c in CAUSES],
        ],
    )


def evaluate(pred):
    rows = []
    for scenario in SCENARIOS:
        for action in ("raise", "hold"):
            part = pred.loc[(pred.scenario == scenario) & (pred.action == action)]
            for basis in ("canonical", "outcome"):
                outcomes = part[basis]
                if not outcomes.isin([*CAUSES, "unknown"]).all():
                    raise ValueError("Unknown winner category")
                known = outcomes.isin(CAUSES)
                n = len(part)
                for c in CAUSES:
                    y = outcomes == c
                    p = part[f"p_{c}"]
                    rows.append(
                        dict(
                            scenario=scenario,
                            action=action,
                            evidence=basis,
                            cause=c,
                            n=n,
                            episodes=part.group.nunique(),
                            known=int(known.sum()),
                            observed=int(y.sum()),
                            predicted=p.mean(),
                            factual_lower=y.sum() / n if n else np.nan,
                            factual_upper=(y.sum() + (~known).sum()) / n if n else np.nan,
                            prediction_on_resolved=p[known].mean(),
                            brier_resolved=((p[known] - y[known].astype(float)) ** 2).mean(),
                        )
                    )
    return pd.DataFrame(rows)


def first_raise_bounds():
    facts = pd.read_parquet(OUT / "support/factual_slots.parquet")
    first = (
        facts.loc[facts.action.eq("raise") & ~facts.lag_sensitivity_only]
        .sort_values(["parent_height", "group"])
        .drop_duplicates("group")
    )
    rows = []
    for role, mask, last in (
        ("fit", first.day < DAYS[0], "2026-07-19"),
        ("replay", first.day >= DAYS[0], DAYS[-1]),
    ):
        part = first.loc[mask]
        groups = [("all", -1, -1, part)]
        groups.extend(
            ("slot_age", slot, age, s)
            for (slot, age), s in part.groupby(["active_slot", "age_band"])
        )
        for facet, slot, age, s in groups:
            for label, proof in (
                ("outcome", "proof_until_day"),
                ("weak_label", "weak_proof_until_day"),
            ):
                status = s[label].where(s[proof] <= last, "unknown")
                unknown = int(status.eq("unknown").sum())
                for cause in CAUSES:
                    hits = int(status.eq(cause).sum())
                    rows.append(
                        dict(
                            role=role,
                            facet=facet,
                            active_slot=slot,
                            age_band=age,
                            evidence=label,
                            cause=cause,
                            episodes=len(s),
                            observed=hits,
                            unknown=unknown,
                            lower=hits / len(s) if len(s) else np.nan,
                            upper=(hits + unknown) / len(s) if len(s) else np.nan,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "first_raise_cause_bounds.csv", index=False)


def run():
    blocks = pd.read_parquet(DATA / "end_to_end/cohort/blocks.parquet").set_index("parent_height")
    single_hash(blocks)
    first_raise_bounds()
    risk = pd.read_parquet(OUT / "histories/risk.parquet", filters=[("day", "in", list(DAYS))])
    first = pd.to_datetime(risk.first_seen_ms, unit="ms", utc=True)
    risk = risk.loc[
        risk.eligible
        & risk.same_transfer
        & risk.common_origin
        & first.dt.date.astype(str).isin(DAYS)
    ].copy()
    versions = pd.read_parquet(
        OUT / "histories/versions.parquet", filters=[("group", "in", list(risk.group.unique()))]
    )
    pred = forecast(risk, versions, blocks, environments(blocks)["history"])
    pred.to_parquet(OUT / "calibration_versions_micro.parquet", index=False)
    pd.concat(
        [
            evaluate(pred.loc[pred.wide_cap.eq(flag)]).assign(cap_sample=label)
            for flag, label in [(True, "policy_wide"), (False, "narrow_cap_diagnostic")]
        ],
        ignore_index=True,
    ).to_csv(OUT / "calibration_versions.csv", index=False)


if __name__ == "__main__":
    run()
