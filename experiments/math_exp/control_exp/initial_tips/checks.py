"""Reconcile against the local independent roster sample and size a possible field test."""

import gzip
import json
from math import ceil

import numpy as np
import pandas as pd
from scipy.stats import norm

from .match import DAYS, HOURS, prepare, select
from .raw import directory
from .replay import OUT, Q, old


def check_rosters(day, f, parents):
    d = directory(day)
    file = d / "candidates.jsonl.gz"
    assert old.sha(file) == old.read(d / "extension_complete.json")["sha256"][file.name]
    with gzip.open(file, "rt") as stream:
        r = pd.DataFrame(
            [
                row
                for row in map(json.loads, stream)
                if row["parent_height"] in parents.index and row["gas"] == 21000
            ]
        )
    assert (r.outcome_complete_block & r.outcome_target_height.eq(r.parent_height + 1)).all()
    counts = r.groupby("parent_height").size().reindex(parents.index, fill_value=0)
    sampled = (parents.index + 1).isin(old.read(d / "extension_plan.json")["targets"])
    old.eq(counts[sampled], parents.type2_gas21000[sampled])
    compare = f[f.parent_height.isin(parents.index[sampled])].merge(
        r, on=["parent_height", "tx_hash"], validate="one_to_one", suffixes=("", "_ref")
    )
    assert len(compare) == parents.first_cutoff[sampled].sum()
    for c in [
        "sender",
        "nonce",
        "age_ms",
        "tip_cap",
        "fee_cap",
        "nonce_status",
        "same_nonce_hashes",
        "fee_admissible",
        "effective_tip_wei",
    ]:
        old.eq(compare[c].fillna(-1), compare[c + "_ref"].fillna(-1))
    old.eq(compare.y, compare.outcome_included_next)
    return dict(
        sample_parents=int(sampled.sum()),
        sample_pending=len(r),
        sample_first=len(compare),
        sample_events=int(compare.y.sum()),
    )


def audit(risk, parents):
    f = prepare(risk, parents)
    by_day, prices, failures = [], [], []
    a, b = select(f, "fresh", 20)
    # Check the reason for lack of support using only covariates.
    for r in b.itertuples():
        g = a[(a.cutoff_ms <= r.cutoff_ms) & (a.period == r.period)]
        same = g[g.nonce_status == r.nonce_status]
        eligible = same[same.fee_cap.between(r.fee_cap / 4, r.fee_cap * 4)]
        failures.append(
            dict(
                parent=r.parent_height,
                day=r.day,
                cap=r.fee_cap,
                tip=r.tip_cap,
                age=r.age_ms,
                A_past_or_same=len(g),
                A_nonce=len(same),
                A_max_cap=same.fee_cap.max(),
                A_cap=len(eligible),
            )
        )
    pd.DataFrame(failures).to_csv(OUT / "primary_overlap.csv", index=False)
    for day in DAYS:
        g = f[f.day == day]
        p = parents[parents.day == day].set_index("parent_height")
        assert g.data_size.eq(0).all()
        counts = check_rosters(day, g, p)
        source = old.read(OUT / day / "sources.json")
        by_day.append(
            dict(
                day=day,
                raw=source["raw_rows"],
                origins=len(p),
                rosters=p.roster.sum(),
                pending=p.observed_hashes.sum(),
                groups=p.sender_nonce_groups.sum(),
                type2=p.type2_hashes.sum(),
                gas21000=p.type2_gas21000.sum(),
                first=len(g),
                unambiguous=g.initial.sum(),
                unknown=g.y.isna().sum(),
                exact_B=(g.tip_cap == Q["low"]).sum(),
                exact_A=(g.tip_cap == Q["A"]).sum(),
                post_alternative=g.alternative.sum(),
                rival_won=g.other_won.sum(),
                **counts,
            )
        )
        for arm, q in (("A", Q["A"]), ("B", Q["low"])):
            declared = (g.tip_cap - q).abs() * 100 <= 20 * q
            effective = ((g.effective_tip_wei - q).abs() * 100 <= 20 * q).fillna(False)
            for name, mask in [
                ("all", g.initial | ~g.initial),
                ("declared", declared),
                ("effective", effective),
            ]:
                if name == "all" and arm == "B":
                    continue
                x = g[mask]
                prices.append(
                    dict(
                        day=day,
                        price="all" if name == "all" else arm,
                        basis=name,
                        n=len(x),
                        invalid=(~x.fee_admissible).sum(),
                        limited=x.clipped.sum(),
                        full=(x.fee_admissible & ~x.clipped).sum(),
                        wide=x.wide_cap.sum(),
                        unambiguous=x.initial.sum(),
                        gaps=x.nonce_status.eq("after_observed_gap").sum(),
                        ties=x.timestamp_tie.sum(),
                        previous_day=x.previous_day.sum(),
                        alternative=x.alternative.sum(),
                        other_won=x.other_won.sum(),
                        unknown=x.y.isna().sum(),
                        hits=x.y.sum(),
                    )
                )
    pd.DataFrame(by_day).to_csv(OUT / "denominator.csv", index=False)
    pd.DataFrame(prices).to_csv(OUT / "caps.csv", index=False)
    f.groupby(["day", "initial", "basis", "alternative", "other_won"], dropna=False).size().rename(
        "n"
    ).reset_index().to_csv(OUT / "versions.csv", index=False)
    # Additional validation: as-of measured exposure, not implied pool admission.
    assert (f.cutoff_ms // HOURS == f.period).all()


def pilot():
    data = pd.read_csv(OUT / "rates.csv").query('width==20 and day=="all"')
    sizes = []
    for label in ["fresh", "slot", "uncut", "variance_max"]:
        g = data[data.window == label]
        prob = g.events.sum() / g.resolved.sum() if len(g) else 0.5
        for row in pd.read_csv(OUT / "thresholds.csv").itertuples():
            d = row.threshold_pp / 100
            n = ceil(2 * prob * (1 - prob) * ((norm.ppf(0.975) + norm.ppf(0.9)) / d) ** 2)
            sizes.append(
                dict(
                    window=label,
                    hits=g.events.sum(),
                    resolved=g.resolved.sum(),
                    p=prob,
                    scenario=row.scenario,
                    margin_pp=100 * d,
                    n_arm=n,
                    total=2 * n,
                    arm_de2_missing05=ceil(2 * n / 0.95),
                )
            )
    pd.DataFrame(sizes).to_csv(OUT / "pilot.csv", index=False)


def visibility(parents):
    """Count feed coverage of canonical children, without selecting donors by this outcome."""
    from ..version_validation.history_sources import batches

    blocks = pd.read_parquet(old.BASE / "end_to_end/cohort/blocks.parquet").set_index(
        "parent_height"
    )
    for day in DAYS:
        folder = OUT / day
        path = directory(day) / (day + ".csv.zip")
        cache = OUT / ("visibility_" + day + ".csv")
        proof = cache.with_suffix(".json")
        frame = parents[parents.day == day]
        h = frame.parent_height.to_numpy()
        if proof.exists():
            stamp = old.read(proof)
            assert stamp["sha256"] == old.sha(cache) and stamp["source"] == old.sha(
                folder / "sources.json"
            )
            old.eq(pd.read_csv(cache).parent_height, h)
            continue
        children = blocks.loc[h + 1]
        cut = frame.cutoff_ms.to_numpy()
        seen = np.zeros((len(h), 3), dtype=np.int64)
        cols = ["timestamp_ms", "included_at_block_height", "included_block_timestamp_ms"]
        for batch in batches(path, cols):
            t, reported, s = batch.fill_null(0).to_numpy().T
            i = np.searchsorted(h, reported - 1).clip(0, len(h) - 1)
            aligned = (reported == h[i] + 1) & (s == 1000 * children.timestamp.to_numpy()[i])
            for j, mask in enumerate([aligned, aligned & (t <= cut[i]), aligned & (t > s + 1000)]):
                seen[:, j] += np.bincount(i[mask], minlength=len(h))
        assert np.all(seen[:, 0] <= children.tx_count.to_numpy())
        assert old.read(folder / "sources.json")["rpc_added"] == 0
        pd.DataFrame(
            dict(
                parent_height=h,
                tx_count=children.tx_count.to_numpy(),
                aligned=seen[:, 0],
                seen_by_parent=seen[:, 1],
                seen_after_child_cutoff=seen[:, 2],
            )
        ).to_csv(cache, index=False)
        old.save(proof, dict(sha256=old.sha(cache), source=old.sha(folder / "sources.json")))
