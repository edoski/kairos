import csv
import io
import json
import zipfile
from types import SimpleNamespace
from urllib.error import URLError

import pytest

from experiments.math_exp.control_exp import mempool_audit as audit


@pytest.fixture
def store(tmp_path):
    return audit.PilotStore(tmp_path / "pilot", download_limit=2_000_000, local_limit=20_000_000)


def transaction(index=1, **changes):
    row = dict.fromkeys(audit.CSV_COLUMNS, "0")
    row.update(
        timestamp_ms="1784419201000",
        hash="0x" + f"{index:064x}",
        chain_id="1",
        **{"from": "0x" + "a" * 40, "to": "", "sources": '["node"]'},
        value=str(2**100 + 1),
        nonce=str(index),
        gas="21000",
        gas_tip_cap="10",
        gas_fee_cap="100",
        tx_type="2",
        included_at_block_height="123",
        included_block_timestamp_ms="1784419200000",
        inclusion_delay_ms="-1000",
    )
    row.update(changes)
    return row


def archive(tmp_path, rows):
    data = io.StringIO()
    writer = csv.DictWriter(data, audit.CSV_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    path = tmp_path / "sample.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr("transactions.csv", data.getvalue())
    return path


@pytest.mark.parametrize(
    "text, expected",
    [
        (str(2**100 + 1), 2**100 + 1),
        ("0xffff", 65535),
        ("-6000", -6000),
        ("", None),
        ("\\N", None),
        ("0", 0),
    ],
)
def test_exact_integers(text, expected):
    assert audit.exact_int(text) == expected


@pytest.mark.parametrize("text", ["1e9", "123.0", "NaN", "Infinity"])
def test_no_float_coercion(text):
    with pytest.raises(ValueError):
        audit.exact_int(text)


def test_chunk_audit_preserves_unresolved_negative_and_cross_day(tmp_path, store):
    first = transaction()
    rows = [
        first,
        transaction(
            2, included_at_block_height="0", included_block_timestamp_ms="0", inclusion_delay_ms="0"
        ),
        transaction(
            3,
            timestamp_ms="1784505599000",
            included_block_timestamp_ms="1784505600000",
            inclusion_delay_ms="1000",
        ),
        first,
        transaction(1, gas="22000"),
        transaction(4, gas_fee_cap="1e9"),
        transaction(5, chain_id="2"),
    ]
    path = archive(tmp_path, rows)
    result = audit.audit_archive(path, store, block_rows=2)
    assert result["counts"]["rows"] == 7
    assert result["counts"]["duplicate_hash"] == 2
    assert result["counts"]["conflicting_duplicate_hash"] == 1
    assert result["counts"]["inclusion_unresolved"] == 1
    assert result["counts"]["included_after_day"] == 1
    assert result["counts"]["negative_delay_recorded"] == 5
    assert result["counts"]["wrong_or_missing_chain"] == 1
    assert result["fields"]["gas_fee_cap"]["invalid_integer"] == 1
    assert result["hourly_utc"][0] == 6 and result["hourly_utc"][23] == 1
    sample = {r["raw"]["hash"]: r for r in result["sample"]}
    assert sample[rows[1]["hash"]]["integers"]["included_at_block_height"] == 0
    assert "after_midnight" in sample[rows[2]["hash"]]["strata"]
    assert first["hash"] not in sample
    assert sample[rows[1]["hash"]]["integers"]["value"] == 2**100 + 1
    assert not (store.directory / "audit.partial.sqlite").exists()


def test_sampling_independent_of_input_order_and_chunk_size(tmp_path, store):
    rows = [transaction(i, nonce="7") for i in range(1, 12)]
    result = audit.audit_archive(archive(tmp_path, rows), store, block_rows=2)
    reverse = audit.audit_archive(archive(tmp_path, rows[::-1]), store, block_rows=7)
    assert result["sample"] == reverse["sample"]
    assert result["counts"]["sender_nonce_multiple_hash_groups"] == 1


def test_malformed_type2_stays_in_audit_but_not_clean_sample(tmp_path, store):
    rows = [
        transaction(1, to="broken-address"),
        transaction(2, gas="0"),
        transaction(3, gas_fee_cap="1"),
        transaction(4, nonce="-1"),
    ]
    result = audit.audit_archive(archive(tmp_path, rows), store, block_rows=1)
    assert result["counts"]["rows"] == 4
    assert result["counts"]["invalid_to"] == 1
    assert result["counts"]["clean_type2_rows"] == 0
    assert result["sample"] == []


def test_wrong_schema_and_multiple_members_fail(tmp_path):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as zipped:
        zipped.writestr("data.csv", "hash,nonce\nx,1\n")
    with pytest.raises(ValueError, match="Schema"):
        list(audit.csv_chunks(path))
    with zipfile.ZipFile(path, "a") as zipped:
        zipped.writestr("other.csv", "x\n")
    with pytest.raises(ValueError, match="solo CSV"):
        list(audit.csv_chunks(path))


class Response(io.BytesIO):
    status = 200

    def __init__(self, body, url, length=True):
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body))} if length else {}
        self.url = url

    def geturl(self):
        return self.url


def test_download_cache_and_persistent_budget(monkeypatch, store):
    url = "https://example.org/data"
    calls = []

    def open_response(request, timeout):
        assert timeout == 25
        calls.append(request)
        return Response(b"abc", url)

    monkeypatch.setattr(audit, "urlopen", open_response)
    path = store.fetch(url, "data", 10)
    assert path.read_bytes() == b"abc"
    reopened = audit.PilotStore(store.directory, 2_000_000, 20_000_000)
    assert reopened.fetch(url, "data", 10) == path
    assert len(calls) == 1
    assert reopened.state["charged_bytes"] == 3
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Cache alterata"):
        reopened.fetch(url, "data", 10)


def test_unknown_length_stops_before_exceeding_budget(monkeypatch, tmp_path):
    store = audit.PilotStore(tmp_path / "pilot", 5, 100_000)
    url = "https://example.org/data"
    monkeypatch.setattr(
        audit, "urlopen", lambda *_args, **_kwargs: Response(b"123456789", url, False)
    )
    with pytest.raises(ValueError, match="Limite del corpo"):
        store.fetch(url, "data", 100)
    assert store.state["charged_bytes"] == 5
    assert (store.directory / "data.part").read_bytes() == b"12345"
    with pytest.raises(ValueError, match="parziale"):
        store.fetch(url, "data", 100)


def test_known_length_over_budget_is_not_read(monkeypatch, tmp_path):
    store = audit.PilotStore(tmp_path / "pilot", 2, 100_000)
    url = "https://example.org/data"
    monkeypatch.setattr(audit, "urlopen", lambda *_args, **_kwargs: Response(b"abc", url))
    with pytest.raises(ValueError, match="Content-Length"):
        store.fetch(url, "data", 10)
    assert store.state["charged_bytes"] == 0


def test_truncated_response_and_interruption_keep_budget(monkeypatch, store):
    url = "https://example.org/data"

    def response(*_args, **_kwargs):
        value = Response(b"abc", url)
        value.headers["Content-Length"] = "6"
        return value

    monkeypatch.setattr(audit, "urlopen", response)
    with pytest.raises(ValueError, match="troncata"):
        store.fetch(url, "data", 10)
    assert store.state["charged_bytes"] == 3

    class Interrupted(Response):
        def read(self, size):
            raise URLError("interrupted")

    monkeypatch.setattr(audit, "urlopen", lambda *_args, **_kwargs: Interrupted(b"abc", url))
    with pytest.raises(URLError):
        store.fetch(url, "other", 10)
    assert audit.PilotStore(store.directory, 2_000_000, 20_000_000).state["charged_bytes"] == 6


def test_local_limit_and_untracked_directory(tmp_path, store):
    with pytest.raises(ValueError, match="Limite locale"):
        store.write("large", b"a" * store.local_limit)
    orphan = tmp_path / "orphan"
    orphan.mkdir()
    (orphan / "data").write_text("unknown previous download")
    with pytest.raises(ValueError, match="budget precedente"):
        audit.PilotStore(orphan)


def test_streaming_respects_local_limit_before_read(monkeypatch, tmp_path):
    store = audit.PilotStore(tmp_path / "pilot", 100, 50_000)
    url = "https://example.org/data"
    calls = []

    class CountReads(Response):
        def read(self, size):
            calls.append(size)
            return super().read(size)

    monkeypatch.setattr(audit, "urlopen", lambda *_args, **_kwargs: CountReads(b"abc", url))
    with pytest.raises(ValueError, match="Limite locale"):
        store.fetch(url, "data", 100)
    assert not calls and store.state["charged_bytes"] == 0


@pytest.mark.parametrize("name", ["../escape", "..", "/tmp/escape"])
def test_output_name_cannot_escape_pilot(name, store):
    with pytest.raises(ValueError):
        store.write(name, "unexpected")


def test_rpc_url_secrets_not_recorded(monkeypatch, store):
    url = "https://example.org/private-secret-key?token=private-secret-key"
    monkeypatch.setattr(audit, "urlopen", lambda *_args, **_kwargs: Response(b"{}", url))
    store.fetch(url, "rpc.json", 100, payload=b"{}")
    assert "private-secret-key" not in store.state_path.read_text()


def test_local_reconciliation_is_partial_and_keeps_unresolved(monkeypatch, tmp_path):
    import blockweaver

    path = tmp_path / "blocks.parquet"
    audit.pd.DataFrame(
        {"block_number": [123], "timestamp": [1784419200], "base_fee_per_gas": [50]}
    ).to_parquet(path)
    monkeypatch.setattr(
        blockweaver,
        "open_dataset",
        lambda p: SimpleNamespace(chain_id=1, dataset_id="local-test", data_path=path),
    )
    rows = [
        transaction(),
        transaction(2, included_at_block_height="0"),
        transaction(3, included_block_timestamp_ms="1784419212000"),
        transaction(4, included_at_block_height="124"),
    ]
    sample = [
        {"raw": row, "integers": {c: audit.exact_int(row[c]) for c in audit.INTEGER_COLUMNS}}
        for row in rows
    ]
    result = audit.reconcile_local(sample, tmp_path)
    assert [r["status"] for r in result["rows"]] == [
        "aggregate_consistent",
        "inclusion_unresolved",
        "mismatch",
        "block_not_in_local_dataset",
    ]
    assert result["rows"][0]["effective_tip_wei"] == 10


def test_summary_keeps_unlisted_types_visible():
    text = "Unique transactions: 10\nIncluded on-chain: 8\nNot included: 2\n| 2 | 7 (70%) |"
    assert audit.parse_summary(text) == {
        "unique": 10,
        "included": 8,
        "not_included": 2,
        "types": {"2": 7},
    }


def test_rpc_revert_is_included_and_hash_mismatch_detected(monkeypatch, store):
    row = transaction()
    sample = [
        {
            "raw": row,
            "integers": {c: audit.exact_int(row[c]) for c in audit.INTEGER_COLUMNS},
            "strata": [],
        }
    ]
    block_hash = "0x" + "b" * 64
    tx = {
        "hash": row["hash"],
        "from": row["from"],
        "nonce": "0x1",
        "gas": "0x5208",
        "blockNumber": "0x7b",
        "blockHash": block_hash,
        "maxFeePerGas": "0x64",
        "maxPriorityFeePerGas": "0xa",
        "type": "0x2",
    }
    receipt = {
        "transactionHash": row["hash"],
        "blockNumber": "0x7b",
        "blockHash": block_hash,
        "status": "0x0",
        "effectiveGasPrice": "0x3c",
    }
    block = {
        "hash": block_hash,
        "number": "0x7b",
        "timestamp": hex(1784419200),
        "baseFeePerGas": "0x32",
        "transactions": [row["hash"]],
    }
    replies = {
        "eth_chainId": "0x1",
        "eth_getTransactionByHash": tx,
        "eth_getTransactionReceipt": receipt,
        "eth_getBlockByHash": block,
        "eth_getBlockByNumber": block,
    }

    def fetch(url, name, max_bytes, *, payload):
        method = json.loads(payload)["method"]
        return store.write_json(name, {"result": replies[method]})

    monkeypatch.setattr(store, "fetch", fetch)
    result = audit.reconcile_rpc(sample, store, "https://example.org")
    assert result[0]["status"] == "confirmed" and result[0]["receipt_status"] == 0
    replies["eth_getBlockByNumber"] = {**block, "hash": "0x" + "c" * 64}
    assert audit.reconcile_rpc(sample, store, "https://example.org")[0]["status"] == "mismatch"


def test_report_never_claims_completion_without_data(store):
    report = {
        "checked_at": audit.utc_now(),
        "audit": None,
        "local": None,
        "rpc": [],
        "issues": ["rete non disponibile"],
        "charged_bytes": 0,
        "disk_bytes": store.disk_bytes(),
    }
    text = audit.findings_markdown(report)
    assert "Fase 1 ancora aperta" in text
    assert "nessuna ricevuta verificata" in text
