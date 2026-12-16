"""Common-support comparisons. Prices in wei/gas. Outcomes are read after pairing."""

import numpy as np
import pandas as pd

from .replay import OUT, Q, old

WIDTHS = (0, 10, 20, 30)
WINDOWS = {"fresh": (1000, True), "slot": (12000, True), "uncut": (12000, False)}
HOURS = 3 * 3600 * 1000
COV = [
    "age_ms",
    "base",
    "x",
    "log_cap",
    "wide_cap",
    "no_anchor",
    "log_nonce",
    "zero_value",
    "self_transfer",
    "empty",
    "log_p50",
    "log_pool",
    "gas",
]
DAYS = ("2026-07-20", "2026-07-21")


def select(risk, window, width):
    limit, wide = WINDOWS[window]
    valid = (
        risk.initial
        & (risk.age_ms <= limit)
        & (risk.same_nonce_hashes == 1)
        & risk.nonce_status.ne("after_observed_gap")
        & (risk.tip_cap == risk.effective_tip_wei)
        & (risk.wide_cap if wide else True)
    )

    def near(q):
        return valid & ((risk.tip_cap - q).abs() * 100 <= q * width)

    a, b = near(Q["A"]), near(Q["low"])
    assert not (a & b).any()
    return risk[a], risk[b]


def pairs(a, b, window):
    """Match within calendar strata, then prioritize exact parent and small discrepancies."""
    keys = ["period", "nonce_status", "busy", "wide_cap"]
    agroups = a.groupby(keys).groups
    edges = []
    for key, g in b.groupby(keys):
        if key not in agroups:
            continue
        f = a.loc[agroups[key]]

        def diff(name, f=f, g=g):
            return np.abs(g[name].to_numpy()[:, None] - f[name].to_numpy()[None, :])

        limits = [
            diff("age_ms") / (600 if window == "fresh" else 2000),
            diff("x") / 0.55,
            diff("log_base") / np.log(1.35),
            diff("log_cap") / np.log(4),
        ]
        # The comparison is anchored on B. No later donor or future competition
        # for a donor is admissible, even within the same three-hour stratum.
        ok = (np.maximum.reduce(limits) <= 1.0) & (
            f.cutoff_ms.to_numpy()[None, :] <= g.cutoff_ms.to_numpy()[:, None]
        )
        distance = sum(v**2 for v in limits) + (diff("cutoff_ms") / HOURS) ** 2
        for col in ("log_pool", "log_p50", "log_nonce"):
            distance += 0.1 * diff(col) ** 2
        for col in ("empty", "zero_value", "self_transfer"):
            distance += 0.25 * diff(col) ** 2
        i, j = np.where(ok)
        for ii, jj in zip(i, j, strict=True):
            bi, ai = g.index[ii], f.index[jj]
            same = b.at[bi, "parent_height"] == a.at[ai, "parent_height"]
            edges.append(
                (
                    b.at[bi, "cutoff_ms"],
                    not same,
                    distance[ii, jj],
                    a.at[ai, "tx_hash"],
                    b.at[bi, "tx_hash"],
                    ai,
                    bi,
                )
            )
    used = set()
    take = []
    for *_, ai, bi in sorted(edges):
        if ai not in used and bi not in used:
            take.append((ai, bi))
            used.update([ai, bi])
    ix = pd.DataFrame(take, columns=["A", "B"])
    result = pd.concat(
        [
            df.loc[ix[k]].reset_index(drop=True).add_prefix(k + "_")
            for k, df in (("A", a), ("B", b))
        ],
        axis=1,
    )
    assert (result.A_period == result.B_period).all()
    assert (result.A_cutoff_ms <= result.B_cutoff_ms).all()
    return result


def estimate(p, periods):
    """Average over B parents. Keep the denominator even for censored pairs."""
    d = p.B_y - p.A_y
    out = dict(
        pairs=len(p),
        paired_parents=p.B_parent_height.nunique(),
        parents_A=p.A_parent_height.nunique(),
        same_parent=(p.A_parent_height == p.B_parent_height).sum(),
        resolved_pairs=d.count(),
        discordant=(d.abs() == 1).sum(),
        resolved_delta_pp=100 * d.mean(),
        events_A=p.A_y.sum(),
        events_B=p.B_y.sum(),
        unknown_A=p.A_y.isna().sum(),
        unknown_B=p.B_y.isna().sum(),
        senders_A=p.A_sender.nunique(),
        senders_B=p.B_sender.nunique(),
    )
    tab = pd.DataFrame(
        dict(
            period=p.B_period,
            h=p.B_parent_height,
            lo=p.B_y.fillna(0) - p.A_y.fillna(1),
            hi=p.B_y.fillna(1) - p.A_y.fillna(0),
        )
    )
    avg = tab.groupby(["period", "h"])[["lo", "hi"]].mean().reset_index()
    sums = avg.groupby("period").agg(n=("h", "size"), lo=("lo", "sum"), hi=("hi", "sum"))
    sums = sums.reindex(np.unique(periods), fill_value=0)
    n = len(sums)
    weights = np.random.default_rng(20261212).multinomial(n, [1 / n] * n, 5000)
    draws = weights @ sums.to_numpy(dtype=float)
    valid = draws[:, 0] > 0
    out.update(
        blocks=n,
        active_blocks=(sums.n > 0).sum(),
        empty_boot=(~valid).sum(),
        lower_pp=-100.0,
        upper_pp=100.0,
        boot_lo_pp=np.nan,
        boot_hi_pp=np.nan,
        robust_lo_pp=-100.0,
        robust_hi_pp=100.0,
        adjusted_pp=np.nan,
    )
    if not len(avg):
        return out
    lo, hi = avg.lo.mean(), avg.hi.mean()
    # Unconditional outer bootstrap: a draw with no represented origin is unrestricted.
    ratios = np.divide(draws[:, 1:], draws[:, :1], where=valid[:, None], out=np.zeros((5000, 2)))
    ratios[~valid] = [-1, 1]
    left, right = np.quantile(ratios[:, 0], 0.025), np.quantile(ratios[:, 1], 0.975)
    margin = np.sqrt(2 * np.log(40) * ((sums.n / len(avg)) ** 2).sum())
    out.update(
        lower_pp=lo * 100,
        upper_pp=hi * 100,
        adjusted_pp=lo * 100 if lo == hi else np.nan,
        outer_boot_lo_pp=100 * left,
        outer_boot_hi_pp=100 * right,
        robust_lo_pp=100 * max(-1, min(left, lo - margin)),
        robust_hi_pp=100 * min(1, max(right, hi + margin)),
    )
    if valid.all():
        out.update(boot_lo_pp=100 * left, boot_hi_pp=100 * right)
    return out


def describe(f):
    n = len(f)
    return dict(
        n=n,
        groups=f[["sender", "nonce"]].drop_duplicates().shape[0],
        parents=f.parent_height.nunique(),
        senders=f.sender.nunique(),
        events=f.y.sum(),
        resolved=f.y.count(),
        unknown=f.y.isna().sum(),
        roster_n=f.roster.sum(),
        roster_events=f.loc[f.roster, "y"].sum(),
        alternative=f.alternative.sum(),
        rival_won=f.other_won.sum(),
        rate_resolved=f.y.mean(),
        min_rate=f.y.fillna(0).mean(),
        max_rate=f.y.fillna(1).mean(),
        top_sender_n=f.sender.value_counts().max() if n else 0,
        q_min=f.tip_cap.min(),
        q_max=f.tip_cap.max(),
    )


def balance(a, b, p):
    w = 1 / p.groupby("B_parent_height").B_parent_height.transform("size")
    for col in COV:
        x, y = a[col].astype(float), b[col].astype(float)
        sd = np.sqrt((x.var() + y.var()) / 2)
        for stage in ("before", "after"):
            if stage == "before":
                m1, m2 = x.mean(), y.mean()
            elif len(p):
                m1, m2 = (np.average(p[arm + "_" + col], weights=w) for arm in "AB")
            else:
                m1 = m2 = np.nan
            yield dict(
                stage=stage,
                field=col,
                A=m1,
                B=m2,
                smd=(m2 - m1) / sd if sd > 0 else (0 if m2 == m1 else np.nan),
            )


def prepare(risk, parents):
    blocks = pd.read_parquet(old.BASE / "end_to_end/cohort/blocks.parquet").set_index(
        "parent_height"
    )
    h = parents.parent_height.to_numpy()
    par = blocks.loc[h]
    old.eq(par.cutoff_ms, parents.cutoff_ms)
    old.eq(par.next_base_wei, blocks.loc[h + 1, "base_wei"])
    assert (par.p50_source_height <= h).all()
    f = risk.sort_values(["parent_height", "observed_ms", "tx_hash"], ignore_index=True)
    f["day"] = f.parent_height.map(par.day)
    f["period"] = f.cutoff_ms // HOURS
    f["base"] = f.parent_height.map(par.next_base_wei)
    f["x"] = f.parent_height.map(par.x)
    f["busy"] = f.x >= 1
    f["empty"] = (f.parent_height.map(par.tx_count) == 0).astype(int)
    f["log_p50"] = np.log1p(f.parent_height.map(par.p50_wei))
    f["log_pool"] = np.log1p(
        f.parent_height.map(parents.set_index("parent_height").observed_hashes)
    )
    f["log_cap"] = np.log(f.fee_cap.clip(lower=1))
    f["log_base"] = np.log(f.base)
    f["log_nonce"] = np.log1p(f.nonce)
    f["no_anchor"] = f.nonce_status.eq("no_anchor")
    assert f.gas.eq(21000).all() and f.tx_type.eq(2).all()
    for col in ("zero_value", "self_transfer"):
        f[col] = f[col].astype(int)
    f["y"] = f.y.astype(float)
    assert not f[COV].isna().any().any()
    assert not f[f.initial].duplicated(["sender", "nonce"]).any()
    assert (f.cutoff_ms == f.parent_height.map(par.cutoff_ms)).all()
    assert f.age_ms.eq(f.cutoff_ms - f.observed_ms).all() and f.age_ms.ge(0).all()
    assert f.loc[f.other_won, "y"].eq(0).all() and f.loc[f.roster, "y"].notna().all()
    return f


def analyze(risk, parents):
    f = prepare(risk, parents)
    summaries, balances, contrasts, paired, coverage = [], [], [], [], []
    for window in WINDOWS:
        for width in WIDTHS:
            spec = dict(window=window, width=width)
            a, b = select(f, window, width)
            pair = pairs(a, b, window)
            paired.append(pair.assign(**spec))
            balances.extend(spec | r for r in balance(a, b, pair))
            for day in (*DAYS, "all"):
                mask = parents.day == day if day != "all" else np.ones(len(parents), bool)
                u = parents[mask]

                def subset(df, day=day):
                    return df if day == "all" else df[df.day == day]

                x, y = subset(a), subset(b)
                meta = spec | dict(day=day, origins=len(u))
                for arm, df in (("A", x), ("B", y)):
                    summaries.append(meta | dict(arm=arm) | describe(df))
                p = pair if day == "all" else pair[pair.B_day == day]
                stats = estimate(p, u.cutoff_ms // HOURS)
                stats.update(raw_boot(x, y, u.cutoff_ms // HOURS))
                canonical = p.assign(A_y=p.A_y.where(p.A_roster), B_y=p.B_y.where(p.B_roster))
                roster = estimate(canonical, u.cutoff_ms // HOURS)
                stats.update(
                    roster_lo_pp=roster["lower_pp"],
                    roster_hi_pp=roster["upper_pp"],
                    roster_pairs=roster["resolved_pairs"],
                )
                direct = p[p.A_parent_height == p.B_parent_height]
                stats["direct_pp"] = estimate(direct, u.cutoff_ms // HOURS)["adjusted_pp"]
                contrasts.append(
                    meta
                    | dict(
                        common=len(set(x.parent_height) & set(y.parent_height)),
                        raw_delta_pp=100 * (y.y.mean() - x.y.mean()),
                    )
                    | stats
                )
            if window == "fresh":
                coverage.append(
                    pd.DataFrame(
                        dict(
                            parent_height=parents.parent_height,
                            width=width,
                            A=parents.parent_height.isin(a.parent_height),
                            B=parents.parent_height.isin(b.parent_height),
                            proxy=parents.parent_height.isin(pair.B_parent_height),
                            direct=parents.parent_height.isin(
                                pair.loc[
                                    pair.A_parent_height == pair.B_parent_height, "B_parent_height"
                                ]
                            ),
                        )
                    )
                )
    for name, rows in [("rates", summaries), ("balance", balances), ("contrasts", contrasts)]:
        pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)
    pp = pd.concat(paired, ignore_index=True)
    pp.to_csv(OUT / "pairs.csv", index=False)
    cover = pd.concat(coverage, ignore_index=True)
    cover.to_csv(OUT / "coverage.csv", index=False)
    return pd.DataFrame(contrasts), pp, cover


def raw_boot(a, b, periods):
    """Jointly draw all observed time intervals. Never condition on non-empty draws."""
    index = np.unique(periods)
    n = len(index)
    draw = np.random.default_rng(20261212).multinomial(n, [1 / n] * n, 5000)

    def rates(f):
        stats = (
            f.assign(lo=f.y.fillna(0), hi=f.y.fillna(1))
            .groupby("period")
            .agg(n=("y", "size"), lo=("lo", "sum"), hi=("hi", "sum"))
            .reindex(index, fill_value=0)
        )
        x = draw @ stats.to_numpy(dtype=float)
        ok = x[:, 0] > 0
        y = np.divide(x[:, 1:], x[:, :1], where=ok[:, None], out=np.zeros((5000, 2)))
        y[~ok] = [0, 1]
        return y, ok

    ar, va = rates(a)
    br, vb = rates(b)
    empty = int((~(va & vb)).sum())
    lo = 100 * np.quantile(br[:, 0] - ar[:, 1], 0.025)
    hi = 100 * np.quantile(br[:, 1] - ar[:, 0], 0.975)
    return dict(
        raw_empty_boot=empty,
        raw_boot_lo_pp=lo if not empty else np.nan,
        raw_boot_hi_pp=hi if not empty else np.nan,
        raw_outer_lo_pp=lo,
        raw_outer_hi_pp=hi,
    )
