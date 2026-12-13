"""Reduce paired origin evidence. Every contrast uses the same UTC block draws."""

import numpy as np
import pandas as pd

from ..epoch_history.evaluate import FEE, MARGIN
from ..predictive_error.reduce import Days
from .evaluate import ARMS, check_result, checkpoint, choose, identifier
from .prepare import EPOCHS, OUT, PLAN, SEEDS, STEPS, fixed, load, read

METRICS = ("cost_wei", "regret_wei", "accuracy_pp", "encoder_crps", "kernel_crps")
COMMON = ["parent_height", "timestamp", "rolling_offset", *FEE]


def trajectories():
    records = []
    for seed in SEEDS:
        fixed_rows = load(fixed(seed, 100))["history"]
        adaptive = read(OUT / f"s{seed}/trajectory.json")["curve"]
        for row in adaptive:
            e = row["epoch"]
            records.append(dict(seed=seed, arm="adaptive", **row))
            guide = None
            if e in EPOCHS:
                name = identifier(seed, "fixed", e)
                guide = read(OUT / name / "selection.json")["guide_crps"]
                if e == 18:
                    assert abs(guide - row["guide_crps"]) < 1e-10
            records.append(
                dict(
                    seed=seed,
                    arm="fixed",
                    epoch=e,
                    updates=e * STEPS,
                    guide_crps=guide,
                    lr=0.001,
                    next_lr=0.001,
                    reduced=False,
                    loss=fixed_rows[e - 1]["loss"],
                    order_sha256=row["order_sha256"],
                )
            )
    return pd.DataFrame(records)


def origin_data(split, seed, arm, e):
    folder = OUT / identifier(seed, arm, e)
    meta = check_result(folder, split, checkpoint(seed, arm, e))
    df = pd.read_parquet(folder / f"{split}.parquet")
    lo, hi = PLAN[split]
    np.testing.assert_array_equal(df.parent_height, np.arange(lo, hi + 1))
    assert meta["n"] == len(df) and meta["total_wei"] == int(df.cost_wei.sum())
    for col in ["encoder_crps", "kernel_crps"]:
        assert (df[col] >= 0).all() and abs(df[col].mean() - meta[col]) < 1e-13
    return df


def outcomes(df, fees):
    off = df.offset.to_numpy().astype(int)
    assert np.all((1 <= off) & (off <= 5))
    cost = fees[np.arange(len(df)), off - 1]
    if "cost_wei" in df:
        np.testing.assert_array_equal(df.cost_wei, cost)
        inferred = (
            np.column_stack(
                [df[MARGIN].to_numpy() >= -16 * np.finfo(float).eps, np.ones(len(df), bool)]
            ).argmax(1)
            + 1
        )
        np.testing.assert_array_equal(inferred, off)
    df["cost_wei"] = cost
    df["regret_wei"] = cost - fees.min(1)
    df["accuracy_pp"] = 100.0 * (off == fees.argmin(1) + 1)
    assert (df.regret_wei >= 0).all()
    return df


def pairs(days, left, right, info):
    result = dict(**info, n=len(left), days=len(days.days))
    for metric in METRICS:
        if metric not in right:
            continue
        diff = left[metric].to_numpy() - right[metric].to_numpy()
        point, lo, hi = days.interval(diff, span=3)
        np.testing.assert_allclose(point, diff.mean(), atol=1e-13, rtol=1e-13)
        result.update(
            {
                f"{metric}_{key}": v
                for key, v in zip(["delta", "lo", "hi"], [point, lo, hi], strict=True)
            }
        )
    for k in ["delta", "lo", "hi"]:
        assert result[f"cost_wei_{k}"] == result[f"regret_wei_{k}"]
    return result


def diagnostics(left, right, info):
    """Use only the first divergent decision, before either rule has stopped."""
    idx = np.arange(len(left))
    delta = (left.cost_wei - right.cost_wei).to_numpy()
    a, b = left.offset.to_numpy(), right.offset.to_numpy()
    changed = a != b
    assert not delta[~changed].any()
    root = (a == 1) != (b == 1)
    cell = (left.kernel_cell != right.kernel_cell).to_numpy()
    shift = np.abs((left.margin_1 - right.margin_1).to_numpy()) * 100
    step = np.minimum(a, b).astype(int).clip(max=4) - 1
    ref = right[MARGIN].to_numpy()[idx, step]
    alt = left[MARGIN].to_numpy()[idx, step]
    near = np.abs(ref) < 0.002
    assert np.all((ref[changed] >= 0) != (alt[changed] >= 0))
    top = np.zeros(len(left), bool)
    top[np.argsort(-np.abs(delta), kind="stable")[: int(np.ceil(len(left) * 0.01))]] = True
    groups = dict(
        all=idx >= 0,
        different_cell=cell,
        same_cell=~cell,
        root_switch=root,
        later_switch=changed & ~root,
        near=changed & near,
        far=changed & ~near,
        largest_abs_1pct=top,
        rest_99pct=~top,
        cheaper=delta < 0,
        dearer=delta > 0,
    )
    for band in range(1, 5):
        groups[f"price_Q{band}"] = left.price_band.to_numpy() == band
    for group, mask in groups.items():
        d = delta[mask]
        changes = mask & changed
        yield dict(
            **info,
            group=group,
            n=len(d),
            cells=int(cell[mask].sum()),
            mean_abs_margin_pp=shift[mask].mean() if len(d) else None,
            first_changed=int(root[mask].sum()),
            block_changed=int(changes.sum()),
            divergent_margin_pp=(
                100 * np.abs(ref[changes] - alt[changes]).mean() if changes.any() else None
            ),
            cheaper=int((d < 0).sum()),
            dearer=int((d > 0).sum()),
            saved_wei=int(-d[d < 0].sum()),
            extra_wei=int(d[d > 0].sum()),
            contribution_wei=int(d.sum()) / len(left),
            delta_wei=d.mean() if len(d) else None,
            encoder_delta=(left.encoder_crps[mask] - right.encoder_crps[mask]).mean()
            if len(d)
            else None,
            kernel_delta=(left.kernel_crps[mask] - right.kernel_crps[mask]).mean()
            if len(d)
            else None,
        )


def summarize(splits):
    selection = read(OUT / "selection.json")
    assert selection == choose()
    choices = selection["selected"]
    curves = trajectories()
    tables, contrasts, diag, daily = [], [], [], []
    for split in splits:
        base = origin_data(split, 2026, "fixed", 18)
        fees = base[FEE].to_numpy(dtype=np.int64)
        outcomes(base, fees)
        days = Days(base.timestamp.to_numpy())
        rolling = outcomes(pd.DataFrame(dict(offset=base.rolling_offset)), fees)
        assert len(days.days) == (14 if split == "selection" else 45)
        for seed in SEEDS:

            def at(arm, e, seed=seed):
                return identifier(seed, arm, e)

            group = {}
            for arm in ARMS:
                for e in EPOCHS:
                    name = at(arm, e)
                    if name not in group:
                        frame = origin_data(split, seed, arm, e)
                        pd.testing.assert_frame_equal(frame[COMMON], base[COMMON], check_exact=True)
                        group[name] = outcomes(frame, fees)
                    df = group[name]
                    row = curves.loc[
                        (curves.seed == seed) & (curves.arm == arm) & (curves.epoch == e)
                    ].iloc[0]
                    tables.append(
                        dict(
                            split=split,
                            seed=seed,
                            arm=arm,
                            epoch=e,
                            updates=e * STEPS,
                            selected=e == choices[f"s{seed}/{arm}"],
                            n=len(df),
                            days=len(days.days),
                            total_wei=int(df.cost_wei.sum()),
                            lr=row.lr,
                            guide_crps=row.guide_crps,
                            **{col: df[col].mean() for col in METRICS},
                            rolling_cost_wei=rolling.cost_wei.mean(),
                            rolling_regret_wei=rolling.regret_wei.mean(),
                            rolling_accuracy_pp=rolling.accuracy_pp.mean(),
                            source=f"{name}/{split}.parquet",
                        )
                    )
            group.update(rolling=rolling, original=base)
            sa, sf = (choices[f"s{seed}/{a}"] for a in ("adaptive", "fixed"))
            specs = [("same_epoch", at("adaptive", e), at("fixed", e)) for e in EPOCHS]
            specs.append(("selected", at("adaptive", sa), at("fixed", sf)))
            if seed == 2027:
                specs.append(
                    (
                        "transfer_2026",
                        at("adaptive", choices["s2026/adaptive"]),
                        at("fixed", choices["s2026/fixed"]),
                    )
                )
            for arm in ARMS:
                winner = at(arm, choices[f"s{seed}/{arm}"])
                for label, ref in [
                    ("own18", at(arm, 18)),
                    ("rolling", "rolling"),
                    ("original2026", "original"),
                ]:
                    if label == "original2026" and seed == 2026:
                        continue
                    specs.append((f"selected_{arm}_vs_{label}", winner, ref))
                for e in EPOCHS:
                    for label, ref in [("rolling", "rolling"), ("own18", at(arm, 18))]:
                        specs.append((f"{arm}_vs_{label}", at(arm, e), ref))
            for j, (test, candidate, reference) in enumerate(specs):
                left, right = group[candidate], group[reference]
                info = dict(
                    split=split, seed=seed, test=test, candidate=candidate, reference=reference
                )
                contrasts.append(pairs(days, left, right, info))
                if (test == "same_epoch" and j > 0) or test in {
                    "selected",
                    "fixed_vs_own18",
                    "adaptive_vs_own18",
                }:
                    diag.extend(diagnostics(left, right, info))
                if test == "same_epoch" and j == 3:
                    for i, day in enumerate(days.days):
                        mask = days.ids == i
                        daily.append(
                            dict(
                                **info,
                                day=str(pd.Timestamp(day * 86400, unit="s").date()),
                                n=int(mask.sum()),
                                **{
                                    m: (left[m].to_numpy()[mask] - right[m].to_numpy()[mask]).mean()
                                    for m in METRICS
                                },
                            )
                        )
            del group
    for name, rows in [
        ("curves", curves),
        ("checkpoints", tables),
        ("contrasts", contrasts),
        ("diagnostics", diag),
        ("daily_100", daily),
    ]:
        df = pd.DataFrame(rows)
        path = OUT / f"{name}.csv"
        if path.exists():
            if path.read_text() != df.to_csv(index=False):
                raise ValueError(f"Different table already exists at {path}")
        else:
            df.to_csv(path, index=False)
        print(name, len(df), flush=True)


if __name__ == "__main__":
    summarize(["selection", "replay"])
