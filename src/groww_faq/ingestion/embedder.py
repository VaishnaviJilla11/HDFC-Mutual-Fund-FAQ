"""Phase 3 — Data Embedding.

Embeds every Phase 2 chunk with the configured SentenceTransformer model and
persists explicit, aligned artifacts:

- ``data/phase3_embeddings/embeddings.npy`` (``N x D`` float32, chunk order)
- ``data/phase3_embeddings/embedding_records.jsonl`` (row ↔ chunk ↔ model)
- ``data/phase3_embeddings/embedding_manifest.json`` (model/dimension/hash)

The same :class:`Embedder` class is used by ingestion and retrieval so query
vectors always come from the identical configured model.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from groww_faq.config import ROOT
from groww_faq.logging_utils import get_logger

logger = get_logger(__name__)

# Known dimensions for configured models; used as a sanity check only when known.
EXPECTED_DIMENSIONS = {
    "sentence-transformers/all-MiniLM-L6-v2": 384,
}


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_under(root: Path, value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root / p


def _display_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _detect_model_revision(model: Any) -> str | None:
    """Best-effort Hugging Face revision/commit hash if the library exposes it."""
    try:
        card = getattr(model, "model_card_data", None)
        for attr in ("base_model_revision", "revision"):
            value = getattr(card, attr, None)
            if isinstance(value, str) and value:
                return value
    except Exception:  # noqa: BLE001 - optional metadata only
        pass
    try:
        auto_model = getattr(model[0], "auto_model", None)
        config = getattr(auto_model, "config", None)
        commit = getattr(config, "_commit_hash", None)
        if isinstance(commit, str) and commit:
            return commit
    except Exception:  # noqa: BLE001 - optional metadata only
        pass
    return None


class Embedder:
    """Single embedding class shared by ingestion (Phase 3) and retrieval."""

    def __init__(self, cfg: dict[str, Any], root: Path):
        e = cfg["embedding"]
        self.cfg = cfg
        self.root = Path(root)
        self.model_name = str(e["model_name"])
        self.normalize = bool(e["normalize_embeddings"])
        self.batch_size = int(e["batch_size"])
        self.device = str(e.get("device", "cpu"))
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.model_revision = _detect_model_revision(self.model)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts in order, returning an ``N x D`` float32 matrix."""
        if not texts:
            dim = 0
            try:
                get_dim = getattr(self.model, "get_embedding_dimension", None) or getattr(
                    self.model, "get_sentence_embedding_dimension", None
                )
                if callable(get_dim):
                    dim = int(get_dim() or 0)
            except Exception:  # noqa: BLE001 - empty input fallback
                pass
            return np.zeros((0, dim), dtype=np.float32)
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def _load_chunks(chunks_path: Path) -> list[dict[str, Any]]:
    if not chunks_path.exists():
        return []
    chunks: list[dict[str, Any]] = []
    for line_no, line in enumerate(chunks_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {chunks_path} line {line_no}: {exc}") from exc
        if not isinstance(chunk, dict) or not chunk.get("chunk_id") or not chunk.get("text"):
            raise ValueError(f"Chunk in {chunks_path} line {line_no} lacks chunk_id/text")
        chunks.append(chunk)
    return chunks


def _update_shared_manifest(
    cfg: dict[str, Any],
    root: Path,
    embedding_block: dict[str, Any],
    *,
    phase_status: str,
) -> None:
    data_dir = _resolve_under(root, cfg["paths"].get("data_dir", "data"))
    manifest_path = data_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    timestamp = embedding_block.get("timestamp") or _now_iso()
    manifest["last_run"] = {"phase": "embedding", "timestamp": timestamp, "status": phase_status}
    manifest["embedding"] = embedding_block
    _write_json_atomic(manifest_path, manifest)


def run_embedding(cfg: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """Run Phase 3 — embed all Phase 2 chunks and persist aligned artifacts."""
    root = Path(root)
    phase2_dir = _resolve_under(root, cfg["paths"]["phase2_dir"])
    chunks_path = phase2_dir / "chunks.jsonl"
    out_dir = _resolve_under(root, cfg["paths"]["phase3_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "embedding_manifest.json"
    records_path = out_dir / "embedding_records.jsonl"
    embeddings_path = out_dir / "embeddings.npy"

    started = time.perf_counter()
    timestamp = _now_iso()

    def record_failure(message: str) -> None:
        block = {
            "status": "failed",
            "timestamp": timestamp,
            "embedding_model": cfg.get("embedding", {}).get("model_name", ""),
            "chunk_count": 0,
            "error": message,
            "config_snapshot": copy.deepcopy(cfg.get("embedding", {})),
        }
        _update_shared_manifest(cfg, root, block, phase_status="failed")

    try:
        chunks = _load_chunks(chunks_path)
    except Exception as exc:
        message = f"Failed to read Phase 2 chunks from {chunks_path}: {exc}"
        logger.error(message)
        record_failure(message)
        raise RuntimeError(message) from exc

    if not chunks:
        message = (
            f"No chunks found at {chunks_path}. Run Phase 2 first: "
            "python -m groww_faq.cli chunk"
        )
        logger.error(message)
        record_failure(message)
        raise RuntimeError(message)

    logger.info(
        "Starting Phase 3 embedding for %d chunks (model=%s, device=%s)",
        len(chunks),
        cfg["embedding"]["model_name"],
        cfg["embedding"].get("device", "cpu"),
    )

    try:
        embedder = Embedder(cfg, root)
        texts = [str(chunk["text"]) for chunk in chunks]
        vectors = embedder.encode(texts)

        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise RuntimeError(
                f"Embedding shape mismatch: got {vectors.shape}, expected ({len(chunks)}, D)"
            )
        if vectors.shape[1] <= 0:
            raise RuntimeError("Embedding matrix has zero dimensions")
        if not np.isfinite(vectors).all():
            raise RuntimeError("Embedding matrix contains NaN or infinite values")
        expected_dim = EXPECTED_DIMENSIONS.get(embedder.model_name)
        if expected_dim is not None and int(vectors.shape[1]) != expected_dim:
            raise RuntimeError(
                f"Unexpected embedding dimension {vectors.shape[1]} for "
                f"{embedder.model_name}; expected {expected_dim}"
            )

        # Persist vectors atomically so no partial .npy is left behind.
        tmp_embeddings = out_dir / "embeddings.tmp.npy"
        np.save(tmp_embeddings, vectors.astype(np.float32))
        tmp_embeddings.replace(embeddings_path)

        records_lines = [
            json.dumps(
                {
                    "row_index": idx,
                    "chunk_id": chunk["chunk_id"],
                    "source_url": chunk["source_url"],
                    "embedding_model": embedder.model_name,
                },
                ensure_ascii=False,
            )
            for idx, chunk in enumerate(chunks)
        ]
        _write_text_atomic(records_path, "\n".join(records_lines) + "\n")

        chunks_hash = _sha256_file(chunks_path)
        duration = round(time.perf_counter() - started, 3)
        embedding_manifest = {
            "status": "ok",
            "timestamp": timestamp,
            "embedding_model": embedder.model_name,
            "model_revision": getattr(embedder, "model_revision", None),
            "normalize_embeddings": embedder.normalize,
            "dimension": int(vectors.shape[1]),
            "dtype": str(vectors.dtype),
            "chunk_count": len(chunks),
            "chunks_content_hash": chunks_hash,
            "batch_size": embedder.batch_size,
            "device": embedder.device,
            "duration_seconds": duration,
        }
        _write_json_atomic(manifest_path, embedding_manifest)

        shared_block = {
            "status": "ok",
            "timestamp": timestamp,
            "embedding_model": embedder.model_name,
            "model_revision": getattr(embedder, "model_revision", None),
            "normalize_embeddings": embedder.normalize,
            "dimension": int(vectors.shape[1]),
            "dtype": str(vectors.dtype),
            "chunk_count": len(chunks),
            "chunks_content_hash": chunks_hash,
            "batch_size": embedder.batch_size,
            "device": embedder.device,
            "duration_seconds": duration,
            "outputs": {
                "embeddings": _display_path(embeddings_path, root),
                "embedding_records": _display_path(records_path, root),
                "embedding_manifest": _display_path(manifest_path, root),
            },
            "config_snapshot": copy.deepcopy(cfg.get("embedding", {})),
        }
        _update_shared_manifest(cfg, root, shared_block, phase_status="ok")

        logger.info(
            "Phase 3 complete: %d chunks -> embeddings shape %s (%s, duration=%ss)",
            len(chunks),
            tuple(int(x) for x in vectors.shape),
            embedder.model_name,
            duration,
        )
        return embedding_manifest
    except Exception as exc:
        message = f"Phase 3 embedding failed: {exc}"
        logger.error(message)
        record_failure(message)
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(message) from exc
