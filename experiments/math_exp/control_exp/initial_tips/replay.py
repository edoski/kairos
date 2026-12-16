"""Frozen bids, validation margins and paired sensitivity to the first hash."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .. import audit_miscela_b as old

OUT = Path("outputs/control_exp/initial_tips")
PROTOCOL = Path("docs/math_dev/protocollo_tip_iniziali.md")
Q = {"A": 10_000_000, "low": 3_191_935, "two": 3_191_935}
TOL = (old.CFG["inclusion_tolerance"], old.CFG["wait_tolerance"])
assert TOL == (0.001, 0.25)


def weights():
    assert old.sha(old.OUT / "manifest.json") == old.ANCHOR
    rules = [
        r
        for r in old.read(old.OUT / "matching.json")
        if r["policy"] == "B" and r["comparator"] == "A"
    ]
    assert [r["seed"] for r in rules] == [43, 44]
    for r in rules:
        assert (r["left"], r["right"], r["weight"]) == (
            old.key("low", r["seed"]),
            old.key("two", r["seed"]),
            0.1513358553464834,
        )
    w = rules[0]["weight"]
    return dict(A=1.0, low=1 - w, two=w)


def paths(split, sc, head=None):
    """For B, accounts at p1=0 plus p1 times the difference between p1=1 and 0."""
    tape = old.data.load(split)
    take = slice(None, head)
    h = tape["origins"][take]
    ev = old.Evaluator(h)
    w = weights()
    fees = tape["fees"][take]
    old.eq(fees, ev.env.base[ev.children])
    old.eq(tape["cutoff_ms"][take], ev.common.cutoff_ms)
    off = []
    by_k = {}
    for k in old.COMP:
        f = old.ep(k, "instant", split).iloc[take]
        old.eq(f.origin, h)
        old.eq(f.cutoff_ms, ev.common.cutoff_ms)
        q = f[old.cols("q")].to_numpy()
        if k != "A":
            other = old.ep(k, "instant", split, 44).iloc[take]
            old.eq(other.origin, h)
            old.eq(other[old.cols("q")], q)
        v = old.visibility(q, sc)[3]
        assert (v[:, 0] == Q[k]).all() and (f.submit_step == 1).all()
        p = ev.env.hazards(h, v)[0]
        if split == "test" or sc == "instant":
            ref = old.ep(k, sc, split).iloc[take]
            old.eq(ref.origin, h)
            old.eq(ref[old.cols("visible")], v)
            old.close(p, ref[old.cols("p")])
            old.close(
                old.accounts(old.flow(p)[1], fees, v),
                ref[["inclusion", "base_paid", "priority_paid", "mass_steps"]],
            )
        off.append(
            pd.DataFrame(
                dict(
                    origin=h,
                    day=f.day,
                    cutoff_ms=f.cutoff_ms,
                    component=k,
                    weight=w[k],
                    q1=q[:, 0],
                    effective_wide=v[:, 0],
                    base_next=fees[:, 0],
                )
            )
        )
        if k == "A":
            anchor = p[:, 0].copy()
            a = old.accounts(old.flow(p)[1], fees, v)
        else:
            old.close(p[:, 0], anchor)
            p[:, 0] = 0
            zero = old.accounts(old.flow(p)[1], fees, v)
            p[:, 0] = 1
            by_k[k] = np.stack((zero, old.accounts(old.flow(p)[1], fees, v) - zero))
    b0, db = old.mix(by_k, w)
    return (a, anchor, b0, db), pd.concat(off, ignore_index=True)


def metrics(model, p):
    a, anchor, b0, db = model
    assert np.all((0 <= p) & (p <= 1))
    b = b0 + db * p[:, None]
    result = dict(delta1_pp=100 * (p - anchor).mean())
    for arm, raw in zip("AB", (a, b), strict=True):
        s = old.stats(raw.mean(axis=0))
        for key, val in zip(
            ("h5_pp", "latency", "fee", "spend"),
            (100 * s["inclusion"], s["blocks_if_included"], s["paid_if_included"], s["paid"]),
            strict=True,
        ):
            result[arm + "_" + key] = val
            if arm == "B":
                result["delta_" + key] = val - result["A_" + key]
    result["service"] = old.service(result["delta_h5_pp"] / 100, result["delta_latency"])
    return result


def freeze():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    assert len(old.data.load("validation")["origins"]) == 1188
    assert old.data.load("validation")["origins"][-1] + 5 < old.data.load("test")["origins"][0] - 20
    rows = []
    for sc in old.SCENARIOS:
        paths("validation", sc, 32)
        m, _ = paths("validation", sc)
        p = m[1]

        def at(d, p=p, m=m):
            return metrics(m, np.maximum(0, p - d))

        row = dict(scenario=sc, n=len(p), mean_p1=p.mean(), **at(0))
        for key, tol in zip(("h5_pp", "latency", "fee"), (100 * TOL[0], TOL[1], 0), strict=True):

            def gap(d, key=key, tol=tol, at=at):
                x = at(d)["delta_" + key]
                return (abs(x) if key != "fee" else x) - tol

            assert gap(0) < 0
            root = brentq(gap, 0, 1) if gap(1) >= 0 else None
            row["loss_" + key] = None if root is None else -at(root)["delta1_pp"]
        row["threshold_pp"] = min(
            x for k, x in row.items() if k.startswith("loss_") and x is not None
        )
        row["residual"] = m[3][:, 0].mean()
        assert row["threshold_pp"] < 100 * p.min()
        old.close(row["threshold_pp"] * row["residual"] / 100, row["delta_h5_pp"] / 100 + TOL[0])
        rows.append(row)
    OUT.mkdir(exist_ok=True, parents=True)
    file = OUT / "thresholds.csv"
    s = pd.DataFrame(rows).to_csv(index=False, float_format="%.13g")
    if file.exists():
        assert file.read_text() == s, "Validation margins changed"
    else:
        file.write_text(s)
    stamp = OUT / "freeze.json"
    contract = dict(
        protocol=old.sha(PROTOCOL),
        thresholds=old.sha(file),
        archive=old.ANCHOR,
        weights=weights(),
        tolerances=list(TOL),
    )
    if stamp.exists():
        assert old.read(stamp) == contract
    else:
        old.save(stamp, contract)
    print(s, flush=True)


def envelope(model, lower, upper):
    """Sharp marginal extrema under independent boxes on p1, including ratios of sums."""
    a, anchor, b0, db = model
    assert np.all((0 <= lower) & (lower <= upper) & (upper <= 1))
    # numerator, denominator and effect scale
    a = np.column_stack([a[:, 0], a[:, 3], a[:, 1] + a[:, 2]])

    def out(v):
        return np.column_stack([v[:, 0], v[:, 3], v[:, 1] + v[:, 2]])

    left, right = out(b0 + lower[:, None] * db), out(b0 + upper[:, None] * db)
    assert (left[:, 0] > 0).all() and (right[:, 0] > 0).all()
    result = {"delta1_pp": (100 * (lower - anchor).mean(), 100 * (upper - anchor).mean())}
    for key, i, ratio, factor in [
        ("delta_h5_pp", 0, False, 100),
        ("delta_latency", 1, True, 1),
        ("delta_fee", 2, True, 1),
        ("delta_spend", 2, False, 1),
    ]:
        base = a[:, i].sum() / (a[:, 0].sum() if ratio else len(a))

        def extreme(op, i=i, ratio=ratio, base=base, factor=factor):
            if ratio:

                def f(r):
                    return op(left[:, i] - r * left[:, 0], right[:, i] - r * right[:, 0]).sum()

                root = brentq(f, 0, 1 + max((v[:, i] / v[:, 0]).max() for v in (left, right)))
            else:
                root = op(left[:, i], right[:, i]).mean()
            return factor * (root - base)

        result[key] = (extreme(np.minimum), extreme(np.maximum))
    return result


def stress(contrasts, pp):
    ref = pd.read_csv(old.DEST / "replica.csv")
    h = old.data.load("test")["origins"]
    stress_rows, bounds, curve = [], [], []
    for sc in old.SCENARIOS:
        model, offers = paths("test", sc)
        a, p, b0, db = model
        assert np.all(db[:, 0] > 0)
        if sc == "instant":
            offers.to_csv(OUT / "offers.csv", index=False)
            first = offers
        else:
            pd.testing.assert_frame_equal(first, offers)
        base = metrics(model, p)
        for arm in "AB":
            target = ref[(ref.scenario == sc) & (ref.policy == arm)].iloc[0]
            old.close(
                [
                    base[arm + "_h5_pp"] / 100,
                    base[arm + "_fee"],
                    base[arm + "_latency"],
                    base[arm + "_spend"],
                ],
                [target.inclusion, target.paid_if_included, target.blocks_if_included, target.paid],
            )
        stress_rows.append(dict(scenario=sc, window="history", outside="replica", **base))
        for loss in np.arange(0, 30.01, 0.25):
            curve.append(dict(scenario=sc, loss_pp=loss, **metrics(model, p - loss / 100)))
        for row in contrasts.query("day=='all' and width==20").itertuples():
            pair = pp[(pp.window == row.window) & (pp.width == 20)]
            zone = np.isin(h, pair.B_parent_height)
            assert zone.sum() == row.paired_parents
            meta = dict(
                scenario=sc,
                window=row.window,
                n=len(h),
                covered=int(zone.sum()),
                coverage=zone.mean(),
                same_parent=int(
                    pair.loc[
                        pair.A_parent_height == pair.B_parent_height, "B_parent_height"
                    ].nunique()
                ),
            )
            levels = {"robust": (row.robust_lo_pp, row.robust_hi_pp)}
            if np.isfinite(row.boot_lo_pp):
                levels["bootstrap"] = (row.boot_lo_pp, row.boot_hi_pp)
            for interval, (lo, hi) in levels.items():
                ends = [("lo", lo), ("hi", hi)] if zone.any() else [("none", np.nan)]
                if zone.any() and np.isfinite(row.adjusted_pp):
                    ends.append(("estimate", row.adjusted_pp))
                for kind, shift in ends:
                    for case in ("zero_probability", -10, -5, -3, -1, "one_probability"):
                        if isinstance(case, str):
                            v = np.full_like(p, float(case == "one_probability"))
                        else:
                            v = p + case / 100
                        v[zone] = np.clip(p[zone] + shift / 100, 0, 1)
                        stress_rows.append(
                            meta
                            | dict(
                                interval=interval,
                                point=kind,
                                supported_input_pp=shift,
                                outside=case,
                                supported_actual_pp=100 * (v[zone] - p[zone]).mean()
                                if zone.any()
                                else None,
                                **metrics(model, v),
                            )
                        )
                for pop in ["all", "proxy"] if zone.any() else ["all"]:
                    use = zone if pop == "proxy" else np.ones(len(zone), bool)
                    lower = np.where(zone, np.clip(p + lo / 100, 0, 1), 0)
                    upper = np.where(zone, np.clip(p + hi / 100, 0, 1), 1)
                    subset = tuple(part[use] for part in model)
                    limits = envelope(subset, lower[use], upper[use])
                    for metric, (minimum, maximum) in limits.items():
                        bounds.append(
                            meta
                            | dict(
                                interval=interval,
                                population=pop,
                                population_n=int(use.sum()),
                                metric=metric,
                                minimum=minimum,
                                maximum=maximum,
                            )
                        )
        # Verify the original nonlinear flow separately at a nonzero loss.
        chk = {}
        for k in ("low", "two"):
            f = old.ep(k, sc)
            prob = f[old.cols("p")].to_numpy(copy=True)
            prob[:, 0] -= 0.03
            chk[k] = old.accounts(
                old.flow(prob)[1],
                f[old.cols("base_wei")].to_numpy(),
                f[old.cols("visible")].to_numpy(),
            )
        old.close(old.mix(chk, weights()), b0 + db * (p - 0.03)[:, None])
    for name, rows in [("stress", stress_rows), ("bounds", bounds), ("curve", curve)]:
        pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)
