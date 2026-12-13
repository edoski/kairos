"""Aggregate count contract. Never fetch data or initiate an extraction."""

from pathlib import Path

SQL = Path(__file__).with_name("count.sql")


def coverage(targets, counts):
    """Single route, clock and match level. Empty source cells have zero covered mass."""
    if counts.duplicated(["cell", "evidence"]).any() or not counts.cell.isin(targets.cell).all():
        raise ValueError("Duplicate or unknown source cell")
    if set(counts.evidence) - {"canonical", "node", "race"}:
        raise ValueError("Unknown evidence type")
    if not counts.empty:
        numbers = counts.drop(columns="evidence")
        if numbers.isna().any().any() or (numbers < 0).any().any() or (numbers % 1).any().any():
            raise ValueError("Counts must be nonnegative integers")
        if (
            counts.n.eq(0).any()
            or (counts[["resolved1", "resolved5"]].gt(counts.n, axis=0)).any().any()
            or counts.days.gt(counts.parents).any()
            or (counts.accepted_ready + counts.accepted_unavailable + counts.accepted_unknown)
            .ne(counts.accepted)
            .any()
            or counts.one_block_late.gt(counts.new_unavailable).any()
            or counts.both_ready.gt(counts.new_ready).any()
            or (
                counts.evidence.isin(["node", "race"])
                & counts.resolved1.gt(counts.n - counts.admission_unknown)
            ).any()
            or (
                counts.evidence.eq("race")
                & counts.resolved1.gt(counts.n - counts.new_ready_unknown)
            ).any()
            or counts.parents.gt(counts.resolved1).any()
            or not counts[["old5", "new5", "other5", "none5"]]
            .sum(axis=1)
            .eq(counts.resolved5)
            .all()
            or not (counts.resolved5 + counts.unknown5).eq(counts.n).all()
            or not (counts.accepted + counts.rejected + counts.admission_unknown).eq(counts.n).all()
            or not (counts.new_ready + counts.new_unavailable + counts.new_ready_unknown)
            .eq(counts.n)
            .all()
        ):
            raise ValueError("Inconsistent source counts")
    # Local July support is zero for every raise cell, even at the near definition.
    good = counts[
        (counts.resolved1 >= 20)
        & (counts.parents >= 5)
        & (counts.days >= 2)
        & (counts.resolved5 * 10 >= counts.n * 9)
    ]
    linked = good.merge(targets[["cell", "policy", "share_pp"]], on="cell", validate="many_to_one")
    table = linked.groupby(["evidence", "policy"]).share_pp.sum().unstack()
    table = table.reindex(index=["canonical", "node", "race"], columns=["base", "ramp_mix"]).fillna(
        0
    )
    table["both_ge_10pp"] = table.min(axis=1) >= 10
    return table
