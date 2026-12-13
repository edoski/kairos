"""Reconcile the frozen July controls and the 35 previously reported feed histories."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("outputs/control_exp")
OUT = DATA / "version_validation/verification"
DAYS = ("2026-07-20", "2026-07-21")
ARMS = ("base", "rise_3_30m", "rise_10_100m", "rise_30_300m", "rolling_p50")


def array(frame, field):
    return frame[[f"{field}_{j}" for j in range(1, 6)]].to_numpy()


def frozen():
    path = DATA / "full_control/test"
    rows = pd.read_parquet(
        path / "origins.parquet",
        filters=[("policy", "in", list(ARMS)), ("evaluator", "in", ["history", "original"])],
    )
    summary = pd.read_csv(path / "frontier.csv").set_index(["evaluator", "policy"])
    checks, flat = [], []
    for (model, arm), s in rows.groupby(["evaluator", "policy"]):
        s = s.sort_values("origin").reset_index(drop=True)
        if len(s) != 13141 or not s.origin.is_unique or tuple(s.day.unique()) != DAYS:
            raise ValueError("Frozen cohort mismatch")
        q, p, base = (array(s, field) for field in ("q", "p", "base_wei"))
        reach = np.column_stack((np.ones(len(s)), np.cumprod(1 - p[:, :-1], axis=1)))
        inc = reach * p
        live = q >= 0
        terminal = np.prod(1 - p, axis=1)
        if np.any((p < 0) | (p > 1) | ((~live) & (p != 0))):
            raise ValueError("Invalid frozen hazard")
        np.testing.assert_allclose(inc, array(s, "inc"), rtol=0, atol=1e-14)
        np.testing.assert_allclose(inc.sum(axis=1) + terminal, 1, atol=1e-14, rtol=0)
        pay = (inc * (base + np.maximum(0, q))).sum(axis=1) / 1e9
        penalty = terminal * s.M_wei / 1e9
        expected = {
            "paid": pay,
            "inclusion": inc.sum(axis=1),
            "penalty": penalty,
            "objective": pay + penalty,
            "mass_steps": inc @ np.arange(1, 6),
            "attempt_mass": (live * reach).sum(axis=1),
            "unsupported_attempt_mass": (live * ~array(s, "support") * reach).sum(axis=1),
        }
        for field, value in expected.items():
            np.testing.assert_allclose(value, s[field], atol=1e-13, rtol=0)
            np.testing.assert_allclose(np.mean(value), summary.loc[(model, arm), field], atol=1e-13)
        checks.append(
            dict(
                evaluator=model,
                policy=arm,
                origins=len(s),
                max_payment_residual_gwei=float(abs(pay - s.paid).max()),
                max_terminal_residual=float(abs(1 - terminal - inc.sum(axis=1)).max()),
            )
        )
        if arm.startswith("rise_"):
            bellman = rows[(rows.policy == "base") & (rows.evaluator == model)].set_index("origin")
            bellman = bellman.loc[s.origin]
            bq, bp = array(bellman, "q"), array(bellman, "p")
            material = np.maximum(q, bq) > 1.25 * np.minimum(q, bq)
            for j in range(5):
                mask = material[:, j]
                flat.append(
                    dict(
                        evaluator=model,
                        ramp=arm,
                        slot=j + 1,
                        bellman_q=int(bq[0, j]),
                        ramp_q=int(q[0, j]),
                        material_gap=int(mask.sum()),
                        identical_hazard=int((mask & (p[:, j] == bp[:, j])).sum()),
                    )
                )
    pd.DataFrame(checks).to_csv(OUT / "archived_balances.csv", index=False)
    pd.DataFrame(flat).to_csv(OUT / "flat_hazards.csv", index=False)


def historical_pairs():
    hdir = DATA / "e2e_validation/histories"
    blocks = pd.read_parquet(DATA / "end_to_end/cohort/blocks.parquet").set_index("parent_height")
    crosswalk = []
    for day in DAYS:
        pairs = pd.read_parquet(hdir / f"pairs_{day}.parquet")
        pairs = pairs.loc[pairs.common_live_pair & pairs.strictly_rising]
        versions = pd.read_parquet(hdir / f"all_alternatives_{day}.parquet")
        groups = versions[versions.group.isin(pairs.group)].groupby("group")
        for r in pairs.itertuples():
            grp = groups.get_group(r.group)
            wins = grp[grp.confirmed_height > 0]
            assert len(grp) == r.versions and len(wins) <= 1
            by_hash = grp.set_index("tx_hash")
            a, b = by_hash.loc[r.first_hash], by_hash.loc[r.next_hash]
            first_cut = blocks.iloc[int(blocks.cutoff_ms.searchsorted(b.observed_ms))]
            record = dict(
                day=day,
                group=r.group,
                first_hash=r.first_hash,
                raised_hash=r.next_hash,
                origin=r.parent_height,
                deadline_height=r.parent_height + 5,
                first_seen_ms=int(a.observed_ms),
                raised_seen_ms=int(b.observed_ms),
                old_q_wei=int(a.q_wei),
                raised_q_wei=int(b.q_wei),
                versions=len(grp),
                cutoff_height=int(first_cut.name),
                cutoff_ms=int(first_cut.cutoff_ms),
                outcome="unknown",
            )
            if not wins.empty:
                w = wins.iloc[0]
                h = int(w.confirmed_height)
                base = int(blocks.at[h, "base_wei"])
                stamp = int(blocks.at[h, "timestamp"]) * 1000
                kind = {r.first_hash: "old", r.next_hash: "new"}.get(w.tx_hash, "other")
                if w.tx_type != 2 or not (
                    0 <= int(w.q_wei) <= int(w.fee_cap) and w.fee_cap >= base
                ):
                    raise ValueError("Unsupported fee type or implausible included fees in bridge")
                eff = min(int(w.fee_cap), base + int(w.q_wei))
                record.update(
                    winner_hash=w.tx_hash,
                    winner_kind=kind,
                    winner_height=h,
                    outcome=kind if h <= r.parent_height + 5 else "later",
                    winner_timestamp_ms=stamp,
                    wait_blocks_from_first_parent=h - r.parent_height,
                    secs_first_seen_to_header=(stamp - int(a.observed_ms)) / 1000,
                    secs_raised_seen_to_header=(stamp - int(b.observed_ms)) / 1000,
                    known_spent_by_cutoff=h <= first_cut.name,
                    remaining_blocks_at_cutoff=r.parent_height + 5 - first_cut.name,
                    roster_hash=bool(w.roster_verified_hash),
                    base_wei=base,
                    winner_q_wei=int(w.q_wei),
                    winner_cap_wei=int(w.fee_cap),
                    implied_effective_price_wei=eff,
                    implied_effective_tip_wei=eff - base,
                )
            crosswalk.append(record)
    result = pd.DataFrame(crosswalk)
    published = (
        pd.read_csv(hdir / "observed_increases.csv")
        .query("split == 'test' and population == 'all_common_rising'")
        .iloc[0]
    )
    for label, field in dict(
        old="original_wins",
        new="second_wins",
        other="subsequent_wins",
        later="group_later",
        unknown="group_unresolved",
    ).items():
        assert (result.outcome == label).sum() == published[field]
    assert len(result) == published.groups and result.group.is_unique
    result.to_csv(OUT / "previous_35.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    frozen()
    historical_pairs()
