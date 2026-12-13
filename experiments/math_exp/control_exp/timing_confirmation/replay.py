"""Fixed historical dry run. The decision path has no access to the saved historical predictions."""

import gzip
import json
import pickle
from functools import cache

import numpy as np
import pandas as pd
import polars as pl
import torch

from kairos.corpus import BlockFrame
from kairos.min_block_fee import decode_action
from kairos.temporal import FeatureState, transform_feature_rows

from ..continuation_bellman.backward import stop_now
from ..distributional_bellman import sequential
from ..distributional_bellman.capacity import predict
from ..distributional_bellman.combination import immediate
from ..distributional_bellman.research_data import encoder_fit
from ..distributional_bellman.research_kernel import encode
from ..distributional_bellman.study import benchmark
from ..paper_kairos_inference import _released_model
from ..paper_ml_paths import fee_paths
from ..paper_timing_ml import digest
from ..predictive_error.audit import frozen
from ..predictive_error.train import design
from ..temporal_bellman.encoders import predict_encoder
from ..temporal_bellman.kernel import replay, signals
from . import freeze as f
from .verify import compare, save

POLICIES = (*f.BELL, "kairos")


def validate(blocks):
    source = BlockFrame(pl.from_pandas(blocks), chain_id=1)
    if blocks.isna().any().any() or np.any(np.diff(blocks.block_number) != 1):
        raise ValueError("Null field, missing, repeated or unordered height")
    if np.any(np.diff(blocks.timestamp) <= 0):
        raise ValueError("Non-increasing UTC seconds")
    p50, p90 = (blocks[f"effective_priority_fee_per_gas_p{q}"] for q in (50, 90))
    if ((blocks.tx_count < 0) | (p50 < 0) | (p90 < p50)).any():
        raise ValueError("Invalid closed-block activity")
    calculated = immediate(blocks, np.arange(len(blocks)))
    bad = np.flatnonzero(calculated[:-1] != blocks.base_fee_per_gas.to_numpy()[1:])
    if len(bad):
        raise ValueError(f"EIP-1559 mismatch after parent {blocks.block_number.iloc[bad[0]]}")
    return source


def window():
    path = f.corpus()
    start, stop = [int(pd.Timestamp(s, tz="UTC").timestamp()) for s in f.WINDOW]
    parents = pd.read_parquet(
        path,
        columns=["block_number"],
        filters=[("timestamp", ">=", start), ("timestamp", "<", stop)],
    ).block_number.to_numpy()
    a, b = int(parents[0]) - 20, int(parents[-1]) + 5
    blocks = pd.read_parquet(
        path, filters=[("block_number", ">=", a), ("block_number", "<=", b)]
    ).reset_index(drop=True)
    assert f.read(f.TAPE / "manifest.json")["finalized_anchor"]["block_number"] >= b
    np.testing.assert_array_equal(blocks.block_number, np.arange(a, b + 1))
    np.testing.assert_array_equal(blocks.block_number.iloc[20:-5], parents)
    t = blocks.timestamp.to_numpy()
    assert t[19] < start <= t[20] and t[-6] < stop <= t[-5]
    np.testing.assert_array_equal(
        np.unique(t[20:-5] // 86400), np.arange(start, stop, 86400) // 86400
    )
    return blocks


def forecast(blocks, rows, fit):
    seq, static = design(blocks, rows[0], rows[-1])
    prob = {"base": predict(blocks, rows, fit)}
    for arm in ("activity", "tcn"):
        if arm == "tcn":
            seq[:, 1:] = 0
        p = predict_encoder(seq, static, rows - rows[0] + 19, f.VAL / f"{arm}.pt", device="cpu")
        p = p.astype(float)
        prob[arm] = p / p.sum(1, keepdims=True)
    return prob, {a: signals(p, fit["library"]["means"]) for a, p in prob.items()}


def decide(blocks, models, fit):
    source = validate(blocks)
    rows = np.arange(20, len(blocks) - 5)
    heights = blocks.block_number.to_numpy()[rows]
    visible = blocks.iloc[: rows[-1] + 4]
    idx = np.arange(rows[0], rows[-1] + 4)
    prob, x = forecast(visible, idx, fit)
    prices = immediate(visible, idx)
    bands = np.searchsorted(f.CUTS, prices[: len(rows)])
    offsets, q, state = {}, {}, {}
    for arm, model in models.items():
        report, q[arm] = replay(visible, rows, x[arm], model)
        np.testing.assert_array_equal(heights, report.parent_height)
        offsets[arm] = report.offset.to_numpy()
        state[arm] = np.empty(len(rows), dtype=int)
        for band, kernel in enumerate(model["kernels"]):
            use = np.flatnonzero(bands == band)
            state[arm][use] = band * 256 + encode(x[arm][use], kernel["partition"])
    offsets["kairos"] = benchmark(source, heights)
    return dict(prob=prob, signals=x, state=state, offsets=offsets, q=q, bands=bands)


def contexts(blocks):
    desc = f.read(f.ASSETS / "manifest.json")["chains"]["ethereum"]["features"]
    data = transform_feature_rows(
        BlockFrame(pl.from_pandas(blocks), 1),
        ordered_features=tuple(col["name"] for col in desc),
        state=FeatureState(
            means=tuple(col["mean"] for col in desc),
            standard_deviations=tuple(col["standard_deviation"] for col in desc),
        ),
    )
    return torch.from_numpy(data).unfold(0, 20, 1).transpose(1, 2)


@torch.inference_mode()
def cutoff(blocks, models, fit, result):
    """Truncate the block tape itself, including when a policy advances to a later parent."""
    offsets = result["offsets"]
    n = len(offsets["kairos"])
    samples = sorted({0, n // 2, n - 1, *(int(np.argmax(o)) for o in offsets.values())})
    full = contexts(blocks)
    heads = {k: _released_model(f.ASSETS, k, full.shape[-1]) for k in (5, 4, 3, 2)}
    tables = {
        a: [sequential.policy_tables(k) for k in model["kernels"]] for a, model in models.items()
    }
    checks = []
    maxima = dict(prob=0.0, signals=0.0, q_wei=0.0, logits=0.0)

    for i in samples:
        h = int(blocks.block_number.iloc[20 + i])

        @cache
        def prefix(step, i=i):
            at = 20 + i + step
            past = blocks.iloc[: at + 1]
            p, x = forecast(past, np.array([at]), fit)
            ctx = contexts(past.iloc[-21:])
            torch.testing.assert_close(ctx[0], full[i + step], atol=0, rtol=0)
            return p, x, ctx, int(immediate(past, np.array([at]))[0])

        band = int(np.searchsorted(f.CUTS, prefix(0)[3]))
        assert band == result["bands"][i]
        for arm, model in models.items():
            kernel = model["kernels"][band]
            waits, factor = tables[arm][band]
            for step in range(4):
                p, x, _, fee = prefix(step)
                for key, values in (("prob", p), ("signals", x)):
                    observed = values[arm][0]
                    target = result[key][arm][i + step]
                    maxima[key] = max(maxima[key], float(np.max(np.abs(observed - target))))
                    np.testing.assert_allclose(
                        observed,
                        target,
                        atol=1e-6,
                        rtol=0,
                        equal_nan=False,
                        err_msg=f"{arm} {key} h={h} step={step}",
                    )
                s = encode(x[arm], kernel["partition"])[0]
                batch_x = result["signals"][arm][i + step : i + step + 1]
                assert s == encode(batch_x, kernel["partition"])[0], (h, arm, step)
                k = 5 - step
                q = fee * waits[k - 1][s]
                if abs(q - fee) <= sum(factor**j for j in range(k - 1)) + fee * 1e-12:
                    q = sequential.integer_wait(kernel)(k, fee)[s]
                error = float(abs(q - result["q"][arm][i, step]))
                maxima["q_wei"] = max(maxima["q_wei"], error)
                assert error <= 2e-5, (h, arm, step, q)
                send = bool(stop_now(fee, q))
                assert send == (offsets[arm][i] == step + 1), (h, arm, step)
                checks.append((h, arm, k, h + step, "send" if send else "wait"))
                if send:
                    break
            else:
                assert offsets[arm][i] == 5
                checks.append((h, arm, 1, h + 4, "forced"))

        step = 0
        for k, model in heads.items():
            ctx = prefix(step)[2]
            left = model(ctx.contiguous())
            # Reproduce the actual batch in study.benchmark, including the last partial one.
            j = i + step
            start = (j // 256) * 256
            right = model(full[start : min(start + 256, n + 5 - k)].contiguous())
            logits = right.action_logits[j - start]
            error = (left.action_logits[0] - logits).abs().max().item()
            maxima["logits"] = max(maxima["logits"], error)
            torch.testing.assert_close(left.action_logits[0], logits, atol=1e-5, rtol=0)
            vote = int(decode_action(left).item()) + 1
            assert vote == int(decode_action(right)[j - start].item()) + 1, (h, k, j)
            checks.append((h, "kairos", k, h + step, f"vote {vote}"))
            step += int(vote == k)
        assert step + 1 == offsets["kairos"][i], (h, step)
    trace = pd.DataFrame(checks, columns=["origin", "policy", "k", "known_parent", "decision"])
    advanced = trace[(trace.known_parent > trace.origin) & (trace.k > 1)]
    assert set(advanced.policy) == set(POLICIES)
    print("PASS cutoff", len(samples), "origins,", len(advanced), "post-wait decisions", flush=True)
    return trace, dict(
        origins=len(samples),
        rows=len(trace),
        post_wait=len(advanced),
        post_wait_by_policy=advanced.policy.value_counts().to_dict(),
        max_abs=maxima,
    )


def outcomes(fees, offsets):
    best = fees.min(1)
    first = fees.argmin(1) + 1
    cols = {}
    for arm, off in offsets.items():
        assert off.dtype.kind in "iu" and np.all((off >= 1) & (off <= 5))
        cost = fees[np.arange(len(fees)), off - 1]
        cols[arm + "_offset"] = off
        cols[arm + "_cost"] = cost
        cols[arm + "_regret"] = cost - best
        cols[arm + "_hit"] = off == first
    return pd.DataFrame(cols)


def run(lock):
    assert f.versions() == lock["runtime"], f.versions()
    f.verify(lock["source_sha256"])
    # Only the two derived files can be rebuilt. A changed input is always fatal.
    derived = {str((f.OUT / f"{a}.pkl.gz").relative_to(f.ROOT)) for a in f.ARMS}
    hashes = lock["input_sha256"]
    if any(not (f.ROOT / name).exists() for name in derived):
        f.verify({p: v for p, v in hashes.items() if p not in derived})
        f.rebuild(hashes)
    f.verify(hashes)
    torch.set_num_threads(2)
    models = {"base": frozen(f.WINNER)}
    for arm in f.ARMS:
        with gzip.open(f.OUT / f"{arm}.pkl.gz", "rb") as file:
            models[arm] = pickle.load(file)
    fit = encoder_fit()
    blocks = window()
    print("PASS freeze and bounds", len(blocks), "blocks", flush=True)
    smoke = decide(blocks.iloc[: 20 + 256 + 5], models, fit)
    assert all(len(o) == 256 for o in smoke["offsets"].values())
    print("PASS smoke 256", flush=True)
    result = decide(blocks, models, fit)
    for arm in POLICIES:
        np.testing.assert_array_equal(smoke["offsets"][arm], result["offsets"][arm][:256])
    trace, cutoff_checks = cutoff(blocks, models, fit, result)
    rows = np.arange(20, len(blocks) - 5)
    fees = fee_paths(blocks, rows)
    outcomes_df = outcomes(fees, result["offsets"])
    print("PASS replay", len(rows), "parents. Checking historical archives now.", flush=True)
    f.verify(lock["reference_only_sha256"])
    evidence, receipt = compare(blocks, rows, fees, result, outcomes_df)
    receipt.update(manifest_sha256=digest(f.MANIFEST), smoke=256, cutoff=cutoff_checks)
    save(evidence, trace, receipt)
    print(json.dumps(receipt, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    run(f.read(f.MANIFEST))
