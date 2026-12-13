"""Replay dei quattro LSTM Ethereum distribuiti con KAIROS, senza riaddestramento."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
import torch

from experiments.math_exp.control_exp.paper_timing_cohort import (
    DATASET_ID,
    DATASET_SHA256,
    PAPER_WINDOWS,
)
from kairos.config import LstmDefinition
from kairos.corpus import load_corpus_blocks
from kairos.min_block_fee import decode_action
from kairos.modeling import _LstmModel
from kairos.temporal import FeatureState, transform_feature_rows

# Asset pubblicati con il commit e83eff68; l'esportazione include inoltre lo SHA256 di ciascun peso.
PTE_SHA256 = {
    2: "b44df1e4481a1ff370ce6c8e466484c577abe5f58089389fd6958d32a5fb2723",
    3: "574f4f56d7301b586985d8247dd819d82a48175b0a50200bda4f2e7df1d5a4d2",
    4: "09eebbb7b862f3aa78b88a9afa0108b947d5fc5c4bf61bfc93770a0ca8e91622",
    5: "78fdbfd71ee853b91db16c7a68c2d757f1b32543fe5ec0cd9de269b07545aa25",
}
MANIFEST_SHA256 = "baab0192bb24aff672a32a50cd36ebbb28b155ae224b9c1496b78e3e7f1c53e0"
ETHEREUM = UUID(DATASET_ID)
TEST_FIRST, TEST_LAST = PAPER_WINDOWS["testing"]


def _checked_bytes(path: Path, expected_digest: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_digest:
        raise ValueError(f"SHA256 diverso da quello pubblicato: {path.name}")
    return data


def _named_weights(program: bytes) -> dict[str, torch.Tensor]:
    """Legge Program.segments (campo 4) e Program.named_data (7) del formato ET12."""
    if program[4:12] != b"ET12eh00":
        raise ValueError("È richiesto un asset ExecuTorch ET12 con header esteso")

    def scalar(at: int, kind: str = "I") -> int:
        return struct.unpack_from("<" + kind, program, at)[0]

    def field(table: int, index: int) -> int:
        vtable = table - scalar(table, "i")
        return table + scalar(vtable + 4 + 2 * index, "H")

    def vector(table: int, index: int) -> list[int]:
        pointer = field(table, index)
        start = pointer + scalar(pointer)
        return [p + scalar(p) for p in range(start + 4, start + 4 + 4 * scalar(start), 4)]

    root = scalar(0)
    segment_base = scalar(24, "Q")
    segments = vector(root, 4)
    weights = {}
    for entry in vector(root, 7):
        pointer = field(entry, 0)
        string = pointer + scalar(pointer)
        name = program[string + 4 : string + 4 + scalar(string)].decode("ascii")
        if "_copy_" in name:  # Alias dello stesso peso ricorrente ad altri passi temporali.
            continue
        key, digest = name.removeprefix("p_model_").rsplit("_", 1)
        segment = segments[scalar(field(entry, 1))]
        start = segment_base + scalar(field(segment, 0), "Q")
        size = scalar(field(segment, 1), "Q")
        raw = program[start : start + size]
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Parametro non verificato: {name}")
        weights[key] = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
    return weights


def _released_model(assets: Path, horizon: int, feature_count: int) -> _LstmModel:
    program = _checked_bytes(assets / f"ethereum-k{horizon}.pte", PTE_SHA256[horizon])
    weights = _named_weights(program)
    model = _LstmModel(
        LstmDefinition(
            family="lstm",
            hidden=weights["lstm_bias_ih_l0"].numel() // 4,
            layers=sum(name.startswith("lstm_weight_ih_l") for name in weights),
            head_hidden=weights["heads_action_0_bias"].numel(),
            dropout=0.0,
        ),
        feature_count=feature_count,
        actions=horizon,
    )
    state = model.state_dict()
    if weights.keys() != {name.replace(".", "_") for name in state}:
        raise ValueError("Roster dei pesi incompatibile con il modello KAIROS")
    native = {
        name: weights[name.replace(".", "_")].reshape(parameter.shape)
        for name, parameter in state.items()
    }
    model.load_state_dict(native)
    return model.eval()


def _contexts(root: Path, first: int, last: int) -> tuple[torch.Tensor, Path]:
    assets = root / "app/assets/models"
    manifest = json.loads(_checked_bytes(assets / "manifest.json", MANIFEST_SHA256))
    contract = manifest["chains"]["ethereum"]
    corpus = root / "outputs/zenodo-22094893"
    blocks_path = corpus / "datasets" / str(ETHEREUM) / "blocks.parquet"
    with blocks_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DATASET_SHA256:
            raise ValueError("Impronta del corpus Ethereum diversa dalla pubblicazione")
    blocks = load_corpus_blocks(corpus, ETHEREUM)
    context = contract["context_blocks"]
    support = blocks.select_range(first - context, last)
    features = contract["features"]
    rows = transform_feature_rows(
        support,
        ordered_features=tuple(feature["name"] for feature in features),
        state=FeatureState(
            means=tuple(feature["mean"] for feature in features),
            standard_deviations=tuple(feature["standard_deviation"] for feature in features),
        ),
    )
    return torch.from_numpy(rows).unfold(0, context, 1).transpose(1, 2), assets


@torch.inference_mode()
def kairos_actions(
    root: Path, first_parent: int, last_parent: int, batch_size: int = 256
) -> pd.DataFrame:
    """Azioni zero-based. Tre parent addizionali permettono il cascade a deadline fissa."""
    if last_parent < first_parent or batch_size < 1:
        raise ValueError("Estremi delle origini o dimensione batch non validi")
    contexts, assets = _contexts(root, first_parent, last_parent + 3)
    result = pd.DataFrame({"parent_block": np.arange(first_parent, last_parent + 4)})
    for horizon in (5, 4, 3, 2):
        model = _released_model(assets, horizon, contexts.shape[2])
        count = last_parent - first_parent + 1 + (5 - horizon)
        actions = np.empty(count, dtype=np.int8)
        for start in range(0, count, batch_size):
            stop = min(start + batch_size, count)
            actions[start:stop] = decode_action(model(contexts[start:stop].contiguous())).numpy()
        result[f"action_k{horizon}"] = pd.Series(actions, dtype="Int8")
    return result


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _input_fingerprints(root: Path) -> dict[str, str]:
    assets = root / "app/assets/models"
    corpus = root / "outputs/zenodo-22094893/datasets" / str(ETHEREUM)
    expected = {
        corpus / "blocks.parquet": DATASET_SHA256,
        assets / "manifest.json": MANIFEST_SHA256,
        **{assets / f"ethereum-k{k}.pte": digest for k, digest in PTE_SHA256.items()},
    }
    sources = [
        root / "src/kairos" / name
        for name in ("modeling.py", "temporal.py", "min_block_fee.py", "corpus.py", "config.py")
    ]
    sources.extend(
        [
            Path(__file__).resolve(),
            Path(__file__).with_name("paper_timing_cohort.py").resolve(),
            root / "MOBILE.yaml",
        ]
    )
    fingerprints = {str(path.relative_to(root)): _digest(path) for path in [*expected, *sources]}
    if any(fingerprints[str(path.relative_to(root))] != value for path, value in expected.items()):
        raise ValueError("Il corpus o gli asset differiscono dai file pubblicati")
    return fingerprints


def _write_actions(output_dir: Path, frame: pd.DataFrame, fingerprints: dict[str, str]) -> None:
    from tempfile import TemporaryDirectory

    output_dir.mkdir(parents=True, exist_ok=True)
    name = "kairos_ethereum_actions"
    with TemporaryDirectory(dir=output_dir) as temporary:
        parquet = Path(temporary) / f"{name}.parquet"
        metadata = Path(temporary) / f"{name}.json"
        frame.to_parquet(parquet, index=False)
        metadata.write_text(
            json.dumps(
                {
                    "inputs_sha256": fingerprints,
                    "actions_sha256": _digest(parquet),
                    "first_parent": TEST_FIRST,
                    "last_parent_k5": TEST_LAST,
                    "torch": torch.__version__,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        parquet.replace(output_dir / parquet.name)
        metadata.replace(output_dir / metadata.name)


def load_kairos_actions(root: Path, output_dir: Path, refresh: bool = False) -> pd.DataFrame:
    """Ricalcola su richiesta o quando cambia il codice. Verifica gli input anche con cache."""
    root = root.resolve()
    fingerprints = _input_fingerprints(root)
    parquet = output_dir / "kairos_ethereum_actions.parquet"
    metadata = parquet.with_suffix(".json")
    if not refresh and parquet.is_file() and metadata.is_file():
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        if saved["inputs_sha256"] == fingerprints and saved["actions_sha256"] == _digest(parquet):
            return pd.read_parquet(parquet)
    frame = kairos_actions(root, TEST_FIRST, TEST_LAST)
    _write_actions(output_dir, frame, fingerprints)
    return frame
