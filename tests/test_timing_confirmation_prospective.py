"""Synthetic confirmation checks and a separate regression on the frozen June replay."""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from experiments.math_exp.control_exp.timing_confirmation import freeze as f
from experiments.math_exp.control_exp.timing_confirmation.paired import paired
from experiments.math_exp.control_exp.timing_confirmation.prospective import confirm, corpus
from tests.timing_confirmation_fixture import make_fixture


def test_shared_inference_matches_june_archive():
    actual = confirm.infer(confirm.replay.window())
    # Consult the historical outcomes only after deciding and scoring.
    archive = f.OUT / ("dry_run_" + confirm.PARENT_SHA[:12])
    saved = archive / "origins.parquet"
    assert f.digest(saved) == f.read(archive / "checks.json")["sha256"]["origins.parquet"]
    assert len(actual) == 21529
    pd.testing.assert_frame_equal(actual, pd.read_parquet(saved), check_exact=True)


@pytest.fixture(scope="module")
def directory(tmp_path_factory):
    return make_fixture(tmp_path_factory.mktemp("synthetic"))


@pytest.fixture(scope="module")
def tape(directory):
    return pl.read_parquet(directory / "blocks.parquet")


def test_support_and_integrity(tape):
    assert len(corpus.check_window(tape)) == 2134
    invalid = [
        (tape[1:], "20 blocchi.*30000000"),
        (tape[:-1], "cinque esiti.*30002133"),
        (pl.concat([tape[:100], tape[101:]]), "buchi.*30000100"),
        (pl.concat([tape[:101], tape[100:]]), "duplicati.*30000100.*coinvolte 26/2109"),
        (tape.with_columns(next_fee=pl.col("base_fee_per_gas").shift(-1)), "Schema"),
        (tape.drop("tx_count"), "Schema"),
        (tape.with_columns(pl.col("gas_used").cast(pl.Float64)), "Schema"),
    ]
    for broken, reason in invalid:
        with pytest.raises(ValueError, match=reason):
            corpus.check_window(broken)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("timestamp", pl.col("timestamp").shift(1), "timestamp non crescente"),
        ("gas_limit", 1, "gas non valido"),
        ("gas_used", pl.col("gas_limit") + 1, "gas non valido"),
        ("base_fee_per_gas", 0, "base fee non positiva"),
        ("base_fee_per_gas", pl.col("base_fee_per_gas") + 1, "EIP-1559"),
        ("tx_count", -1, "tx_count negativo"),
        ("effective_priority_fee_per_gas_p50", -1, "p50 negativo"),
        ("effective_priority_fee_per_gas_p90", 0, "P90 inferiore"),
        ("tx_count", None, "non disponibile"),
        ("effective_priority_fee_per_gas_p50", None, "non disponibile"),
        ("effective_priority_fee_per_gas_p90", None, "non disponibile"),
    ],
)
def test_invalid_or_unavailable_at_parent(tape, field, value, reason):
    # The next row is available but cannot provide the missing feature at the cutoff.
    at = pl.col("block_number") == 30_000_100
    broken = tape.with_columns(pl.when(at).then(value).otherwise(pl.col(field)).alias(field))
    with pytest.raises(ValueError, match=reason + ".*30000100"):
        corpus.check_window(broken)


def test_absent_day_despite_contiguous_heights(tape):
    ts = pl.col("timestamp")
    day_two = (ts // 86400) == corpus.T0 // 86400 + 1
    broken = tape.with_columns(pl.when(day_two).then(ts - 3600).otherwise(ts).alias("timestamp"))
    with pytest.raises(ValueError, match="giorni UTC assenti.*2027-01-02.*30000109"):
        corpus.check_window(broken)


@pytest.mark.parametrize(
    "table,key,value,reason",
    [
        ("chain", "chain_id", 5, "mainnet"),
        ("finalized_anchor", "tag", "safe", "Finalizzazione"),
        ("finalized_anchor", "block_number", 30_002_132, "Finalizzazione"),
        ("finalized_anchor", "block_hash", "0x" + "0" * 64, "Hash incoerente"),
    ],
)
def test_identity(directory, table, key, value, reason):
    meta = f.read(directory / "manifest.json")
    meta[table][key] = value
    with pytest.raises(ValueError, match=reason):
        corpus.check_identity(meta, True, 0)


def test_guard_before_open_and_separate_modes(monkeypatch, directory, tmp_path):
    class Clock(datetime):
        year_now = 2026

        @classmethod
        def now(cls, tz):
            return datetime(cls.year_now, 3, 1, tzinfo=tz)

    monkeypatch.setattr(corpus, "datetime", Clock)
    with pytest.raises(ValueError, match="Nessuna lettura"):
        corpus.load_corpus(tmp_path / "does-not-exist")
    Clock.year_now = 2027
    with pytest.raises(ValueError, match="vietata in conferma reale"):
        corpus.load_corpus(directory)
    with pytest.raises(ValueError, match="solo per il Corpus sintetico"):
        corpus.load_corpus(tmp_path, fixture=True)
    # Unit check of the export clock, using just a synthetic metadata dictionary.
    meta = f.read(directory / "manifest.json")
    meta.update(dataset_id="different", tool_version="0.3.4", source={"type": "rpc"})
    meta["output"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Data di export"):
        corpus.check_identity(meta, False, corpus.T1)
    meta["completed_at"] = "2027-02-14T23:59:59Z"
    with pytest.raises(ValueError, match="Data di export"):
        corpus.check_identity(meta, False, Clock.now(UTC).timestamp())


def test_stop_before_inference_on_corruption(monkeypatch, tmp_path, tape):
    directory = make_fixture(tmp_path)
    output = tmp_path / "results"
    monkeypatch.setattr(confirm, "infer", lambda _: pytest.fail("unvalidated input scored"))
    path = directory / "blocks.parquet"
    pl.concat([tape[:101], tape[100:]]).write_parquet(path)
    with pytest.raises(ValueError, match="duplicati.*30000100"):
        confirm.run(directory, output, fixture=True)
    tape.with_columns(tx_count=pl.col("tx_count") + 1).write_parquet(path)
    with pytest.raises(ValueError, match="Blockweaver.*30000000"):
        confirm.run(directory, output, fixture=True)
    (directory / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="Manifest della fixture"):
        confirm.run(directory, output, fixture=True)
    assert not output.exists()


def test_fixed_integration_scripts(monkeypatch, tmp_path, directory):
    lock = f.read(confirm.INTEGRATION)
    lock["integration_sha256"] = {}
    path = tmp_path / "incomplete.json"
    path.write_text(json.dumps(lock))
    monkeypatch.setattr(confirm, "INTEGRATION", path)
    with pytest.raises(ValueError, match="integrazione"):
        confirm.run(directory, tmp_path, fixture=True)


def test_missing_policy_stops_before_scoring(monkeypatch, tape):
    blocks = corpus.check_window(tape)
    monkeypatch.setattr(confirm, "load_models", lambda: (None, None))
    monkeypatch.setattr(confirm.replay, "decide", lambda *_: {"offsets": {}})
    monkeypatch.setattr(confirm, "fee_paths", lambda *_: pytest.fail("partial scoring"))
    with pytest.raises(ValueError, match="Policy assente.*30000020"):
        confirm.infer(blocks)


def test_report_includes_touching_zero_as_inconclusive():
    # A purely arithmetic example, with just one non-zero paired difference.
    ts = corpus.T0 + 86400 * np.arange(45)
    frame = pd.DataFrame({"ts": ts})
    for arm in confirm.replay.POLICIES:
        frame[arm + "_cost"] = 1
        frame[arm + "_regret"] = 0
        frame[arm + "_hit"] = True
    frame.loc[0, ["activity_cost", "activity_regret", "activity_hit"]] = [2, 1, False]
    stats, _ = confirm.reduce_cohort(frame, fixture=False)
    assert stats["ci95_wei_by_span_days"]["3"][0] == 0
    assert stats["verdict"] == "inconclusive"
    assert "Esito inconcludente" in confirm.summary(stats)


def test_confirmation_command_on_fixture(directory, tmp_path, monkeypatch, tape):
    historical = f.read(f.MANIFEST)
    forbidden = set(historical["reference_only_sha256"]) | set(historical["input_sha256"])
    forbidden -= set(confirm.artifact_hashes(historical))
    blocked = {f.ROOT / name for name in forbidden}
    original_open = Path.open

    def checked_open(self, *args, **kwargs):
        assert self not in blocked, f"Unexpected historical dependency {self}"
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", checked_open)
    dest = confirm.run(directory, tmp_path, fixture=True)
    assert dest.name == "fixture-" + corpus.FIXTURE_ID
    manifest = f.read(dest / "manifest.json")
    assert manifest["corpus_manifest_sha256"] == corpus.FIXTURE_MANIFEST
    assert manifest["historical_manifest_sha256"] == f.digest(f.MANIFEST)
    assert manifest["integration_manifest_sha256"] == f.digest(confirm.INTEGRATION)
    assert len(manifest["model_sha256"]) == 15
    assert manifest["included"] == 2109 and manifest["excluded"] == 0
    assert manifest["support"] == [30_000_000, 30_002_133]
    assert len(manifest["output_sha256"]) == 4
    for name, sha in manifest["output_sha256"].items():
        assert f.digest(dest / name) == sha
    result = f.read(dest / "results.json")
    assert result["kind"] == "fixture" and result["verdict"] is None
    assert "nessun verdetto" in (dest / "summary.md").read_text()
    records = pd.read_parquet(dest / "origins.parquet")
    np.testing.assert_array_equal(records.parent, tape["block_number"][20:-5])
    np.testing.assert_array_equal(records.ts, tape["timestamp"][20:-5])
    fees = np.lib.stride_tricks.sliding_window_view(tape["base_fee_per_gas"].to_numpy()[21:], 5)
    np.testing.assert_array_equal(records[[f"fee{i}" for i in range(1, 6)]], fees)
    for arm in ("activity", "tcn", "base", "kairos"):
        offsets = records[arm + "_offset"].to_numpy()
        assert np.all((offsets >= 1) & (offsets <= 5))
        costs = fees[np.arange(len(records)), offsets - 1]
        np.testing.assert_array_equal(records[arm + "_cost"], costs)
        np.testing.assert_array_equal(records[arm + "_regret"], costs - fees.min(1))
        np.testing.assert_array_equal(records[arm + "_hit"], offsets == fees.argmin(1) + 1)
        assert result["policy"][arm]["cost_wei"] == costs.mean()
    delta = records.activity_cost - records.kairos_cost
    daily = pd.read_csv(dest / "daily.csv")
    assert len(daily) == 45 and (daily.n.min(), daily.n.max()) == (44, 50)
    expected = paired(records.ts, delta)
    assert daily.to_dict("records") == expected["daily"]
    assert result["ci95_wei_by_span_days"] == expected["ci95_wei_by_span_days"]
    assert result["delta_wei"] == delta.mean()
    # Evidence is immutable, including on an otherwise valid second publication.
    path = dest / "daily.csv"
    path.write_text("other evidence")
    with pytest.raises(FileExistsError, match="nessuna sovrascrittura"):
        confirm.publish(dest, records, daily, result, manifest)
    assert path.read_text() == "other evidence"
