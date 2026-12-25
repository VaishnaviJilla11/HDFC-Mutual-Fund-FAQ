"""Phase 4 — Vector store (ChromaDB).

Persists Phase 2 chunks, Phase 3 embeddings, and scalar metadata into a local
persistent ChromaDB collection for cosine similarity search.

Artifacts:
- ``data/phase4_vectorstore/chroma/`` — persistent ChromaDB directory
- ``data/manifest.json`` — ``vector_store`` block + ``last_run`` (and the
  orchestrator's ``ingest`` block when run through :mod:`groww_faq.ingestion.pipeline`)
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

from groww_faq.config import ROOT
from groww_faq.logging_utils import get_logger

logger = get_logger(__name__)

# Every scalar field persisted alongside a chunk in ChromaDB metadata.
METADATA_FIELDS = (
    "source_id",
    "source_url",
    "page_type",
    "scheme_name",
    "section",
    "fact_label",
    "fetched_at",
    "content_sha256",
)

DEFAULT_UPSERT_BATCH_SIZE = 128


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _resolve_under(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def _display_path(path: Path, root: Path) -> str:
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return str(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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


def _read_jsonl(path: Path, *, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON in {label} ({path}) line {line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise RuntimeError(f"{label} ({path}) line {line_no} must be a JSON object")
        rows.append(row)
    return rows


def _load_chunks(chunks_path: Path) -> list[dict[str, Any]]:
    if not chunks_path.exists():
        raise RuntimeError(
            f"No chunks found at {chunks_path}. Run Phase 2 first: python -m groww_faq.cli chunk"
        )
    chunks = _read_jsonl(chunks_path, label="Phase 2 chunks")
    if not chunks:
        raise RuntimeError(
            f"No chunks found at {chunks_path} (file is empty). Run Phase 2 first: "
            "python -m groww_faq.cli chunk"
        )
    for idx, chunk in enumerate(chunks):
        missing = [
            field
            for field in ("chunk_id", "text", *METADATA_FIELDS)
            if chunk.get(field) in (None, "")
        ]
        if missing:
            raise RuntimeError(
                f"Chunk #{idx} in {chunks_path} is missing required field(s): {', '.join(missing)}"
            )
    return chunks


def _validate_unique_chunk_ids(chunks: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    duplicates: list[str] = []
    for chunk in chunks:
        chunk_id = str(chunk["chunk_id"])
        if chunk_id in seen:
            duplicates.append(chunk_id)
        seen.add(chunk_id)
    if duplicates:
        raise RuntimeError(
            f"Duplicate chunk_id values found ({', '.join(sorted(set(duplicates))[:5])}); "
            "re-run Phase 2 to regenerate deterministic unique chunks"
        )


def _load_embeddings(embeddings_path: Path, chunk_count: int) -> np.ndarray:
    if not embeddings_path.exists():
        raise RuntimeError(
            f"Missing embeddings file at {embeddings_path}. Run Phase 3 first: "
            "python -m groww_faq.cli embed"
        )
    try:
        vectors = np.load(embeddings_path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001 - corrupt .npy surfaces as load error
        raise RuntimeError(f"Failed to load embeddings from {embeddings_path}: {exc}") from exc

    vectors = np.asarray(vectors)
    if vectors.ndim != 2:
        raise RuntimeError(
            f"Embeddings at {embeddings_path} must be a 2-D matrix, got shape {vectors.shape}"
        )
    if vectors.shape[0] != chunk_count:
        raise RuntimeError(
            f"Embedding count mismatch: {vectors.shape[0]} vectors vs {chunk_count} chunks. "
            "Re-run Phase 3 / ingestion: python -m groww_faq.cli ingest"
        )
    if vectors.shape[1] <= 0:
        raise RuntimeError(f"Embeddings at {embeddings_path} have zero dimensions")
    if not np.issubdtype(vectors.dtype, np.floating):
        raise RuntimeError(
            f"Embeddings at {embeddings_path} must be floating point, got dtype {vectors.dtype}"
        )
    vectors = vectors.astype(np.float32, copy=False)
    if not np.isfinite(vectors).all():
        raise RuntimeError(f"Embeddings at {embeddings_path} contain NaN or infinite values")
    return vectors


def _load_records(
    records_path: Path,
    chunks: list[dict[str, Any]],
    embedding_model: str,
) -> list[dict[str, Any]]:
    if not records_path.exists():
        raise RuntimeError(
            f"Missing embedding records at {records_path}. Run Phase 3 first: "
            "python -m groww_faq.cli embed"
        )
    records = _read_jsonl(records_path, label="Phase 3 embedding records")
    if len(records) != len(chunks):
        raise RuntimeError(
            f"Embedding record count mismatch: {len(records)} records vs {len(chunks)} chunks. "
            "Re-run Phase 3 / ingestion: python -m groww_faq.cli ingest"
        )
    for idx, (record, chunk) in enumerate(zip(records, chunks)):
        if record.get("row_index") != idx:
            raise RuntimeError(
                f"Embedding record row_index mismatch at row {idx}: got {record.get('row_index')!r}"
            )
        if record.get("chunk_id") != chunk["chunk_id"]:
            raise RuntimeError(
                f"Embedding record chunk_id mismatch at row {idx}: "
                f"{record.get('chunk_id')!r} != {chunk['chunk_id']!r}. "
                "Re-run Phase 3 / ingestion: python -m groww_faq.cli ingest"
            )
        if record.get("source_url") not in (None, chunk["source_url"]):
            raise RuntimeError(
                f"Embedding record source_url mismatch at row {idx}: "
                f"{record.get('source_url')!r} != {chunk['source_url']!r}"
            )
        if record.get("embedding_model") != embedding_model:
            raise RuntimeError(
                f"Embedding record at row {idx} used model {record.get('embedding_model')!r} "
                f"but config.yaml specifies {embedding_model!r}. Re-run ingestion: "
                "python -m groww_faq.cli ingest"
            )
    return records


def load_phase4_inputs(cfg: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """Load and validate Phase 2 chunks + Phase 3 embeddings/records/manifest."""
    root = Path(root)
    phase2_dir = _resolve_under(root, cfg["paths"]["phase2_dir"])
    phase3_dir = _resolve_under(root, cfg["paths"]["phase3_dir"])
    chunks_path = phase2_dir / "chunks.jsonl"
    embeddings_path = phase3_dir / "embeddings.npy"
    records_path = phase3_dir / "embedding_records.jsonl"
    embedding_manifest_path = phase3_dir / "embedding_manifest.json"

    chunks = _load_chunks(chunks_path)
    _validate_unique_chunk_ids(chunks)

    if not embedding_manifest_path.exists():
        raise RuntimeError(
            f"Missing embedding manifest at {embedding_manifest_path}. Run Phase 3 first: "
            "python -m groww_faq.cli embed"
        )
    embedding_manifest = _read_json(embedding_manifest_path)
    if embedding_manifest.get("status") != "ok":
        raise RuntimeError(
            f"Embedding manifest at {embedding_manifest_path} has status "
            f"{embedding_manifest.get('status')!r}; re-run ingestion: python -m groww_faq.cli ingest"
        )

    configured_model = str(cfg["embedding"]["model_name"])
    persisted_model = embedding_manifest.get("embedding_model")
    if persisted_model != configured_model:
        raise RuntimeError(
            f"Embedding model mismatch: config.yaml specifies {configured_model!r} but the "
            f"persisted embedding manifest used {persisted_model!r}. Re-run ingestion: "
            "python -m groww_faq.cli ingest"
        )

    if "chunk_count" in embedding_manifest and int(embedding_manifest["chunk_count"]) != len(chunks):
        raise RuntimeError(
            f"Embedding manifest chunk_count {embedding_manifest['chunk_count']} does not match "
            f"Phase 2 chunk count {len(chunks)}. Re-run ingestion: python -m groww_faq.cli ingest"
        )

    chunks_hash = _sha256_file(chunks_path)
    persisted_hash = embedding_manifest.get("chunks_content_hash")
    if persisted_hash and persisted_hash != chunks_hash:
        raise RuntimeError(
            "Phase 3 embeddings were generated from a different chunks.jsonl "
            f"(manifest hash {persisted_hash}, current hash {chunks_hash}). "
            "Re-run ingestion: python -m groww_faq.cli ingest"
        )

    vectors = _load_embeddings(embeddings_path, len(chunks))
    persisted_dim = embedding_manifest.get("dimension")
    if persisted_dim is not None and int(persisted_dim) != int(vectors.shape[1]):
        raise RuntimeError(
            f"Embedding manifest dimension {persisted_dim} does not match vectors shape "
            f"{vectors.shape}. Re-run ingestion: python -m groww_faq.cli ingest"
        )

    records = _load_records(records_path, chunks, configured_model)

    return {
        "chunks": chunks,
        "vectors": vectors,
        "records": records,
        "embedding_manifest": embedding_manifest,
        "chunks_content_hash": chunks_hash,
        "paths": {
            "chunks": chunks_path,
            "embeddings": embeddings_path,
            "embedding_records": records_path,
            "embedding_manifest": embedding_manifest_path,
        },
    }


def _validate_chunks_vectors(
    chunks: list[dict[str, Any]],
    vectors: Any,
) -> np.ndarray:
    if not chunks:
        raise RuntimeError("Cannot build collection: no chunks supplied")
    for idx, chunk in enumerate(chunks):
        missing = [
            field
            for field in ("chunk_id", "text", *METADATA_FIELDS)
            if chunk.get(field) in (None, "")
        ]
        if missing:
            raise RuntimeError(
                f"Chunk #{idx} is missing required field(s): {', '.join(missing)}"
            )
    _validate_unique_chunk_ids(chunks)

    array = np.asarray(vectors)
    if array.ndim != 2:
        raise RuntimeError(f"Embeddings must be a 2-D matrix, got shape {array.shape}")
    if array.shape[0] != len(chunks):
        raise RuntimeError(
            f"Embedding count mismatch: {array.shape[0]} vectors vs {len(chunks)} chunks"
        )
    if array.shape[1] <= 0:
        raise RuntimeError("Embeddings have zero dimensions")
    array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise RuntimeError("Embeddings contain NaN or infinite values")
    return array


def _collection_space(collection: Any) -> str | None:
    """Return the configured HNSW space across Chroma API versions."""
    try:
        configuration = getattr(collection, "configuration", None)
        if isinstance(configuration, dict):
            hnsw = configuration.get("hnsw")
            if isinstance(hnsw, dict) and hnsw.get("space"):
                return str(hnsw["space"])
    except Exception:  # noqa: BLE001 - optional inspection
        pass
    metadata = getattr(collection, "metadata", None)
    if isinstance(metadata, dict) and metadata.get("hnsw:space"):
        return str(metadata["hnsw:space"])
    return None


def _open_collection(cfg: dict[str, Any], root: Path) -> tuple[Any, dict[str, Any]]:
    """Create the persistent client and get/create the configured collection."""
    import chromadb
    from chromadb.config import Settings

    vs = cfg["vector_store"]
    provider = str(vs.get("provider", "chromadb"))
    if provider != "chromadb":
        raise RuntimeError(
            f"Unsupported vector_store.provider {provider!r}; this phase supports 'chromadb'"
        )

    persist_dir = _resolve_under(root, vs["persist_directory"])
    persist_dir.mkdir(parents=True, exist_ok=True)
    collection_name = str(vs["collection_name"])
    distance = str(vs.get("distance", "cosine"))

    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": distance},
    )

    space = _collection_space(collection)
    if space is not None and space != distance:
        raise RuntimeError(
            f"Chroma collection {collection_name!r} uses distance space {space!r} but "
            f"config.yaml requests {distance!r}. Use a new collection_name or remove the "
            f"existing collection at {persist_dir} before re-running ingestion."
        )

    info = {
        "client": client,
        "persist_dir": persist_dir,
        "collection_name": collection_name,
        "distance": distance,
        "space": space or distance,
    }
    return collection, info


def _build_collection(
    cfg: dict[str, Any],
    root: Path,
    chunks: list[dict[str, Any]],
    vectors: Any,
) -> tuple[Any, dict[str, Any]]:
    """Validate inputs, refresh per-source chunks, and upsert into ChromaDB."""
    root = Path(root)
    arrays = _validate_chunks_vectors(chunks, vectors)
    collection, info = _open_collection(cfg, root)

    # Prune chunks whose source_id is no longer part of the current corpus
    # (e.g. a removed/renamed source), then replace every current source's
    # chunks so stale chunks after page edits never survive re-ingestion.
    current_source_ids = sorted({str(c["source_id"]) for c in chunks})
    known_source_ids = set(current_source_ids)
    existing = collection.get(include=["metadatas"])
    existing_metadatas = existing.get("metadatas") or []
    stale_source_ids = sorted(
        {
            str(meta["source_id"])
            for meta in existing_metadatas
            if isinstance(meta, dict)
            and meta.get("source_id")
            and str(meta["source_id"]) not in known_source_ids
        }
    )
    for source_id in stale_source_ids:
        collection.delete(where={"source_id": source_id})
    for source_id in current_source_ids:
        collection.delete(where={"source_id": source_id})

    ids = [str(c["chunk_id"]) for c in chunks]
    documents = [str(c["text"]) for c in chunks]
    metadatas = [
        {field: str(c[field]) for field in METADATA_FIELDS}
        for c in chunks
    ]

    batch_size = max(1, int(cfg["vector_store"].get("upsert_batch_size", DEFAULT_UPSERT_BATCH_SIZE)))
    batches = 0
    for start in range(0, len(chunks), batch_size):
        end = min(start + batch_size, len(chunks))
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=arrays[start:end].tolist(),
            metadatas=metadatas[start:end],
        )
        batches += 1

    stats = {
        "stale_sources_removed": stale_source_ids,
        "upsert_batch_size": batch_size,
        "upsert_batches": batches,
        "persist_dir": info["persist_dir"],
        "collection_name": info["collection_name"],
        "distance": info["distance"],
        "space": info["space"],
    }
    return collection, stats


def build_collection(
    cfg: dict[str, Any],
    root: Path,
    chunks: list[dict[str, Any]],
    vectors: Any,
) -> Any:
    """Build/refresh the persistent ChromaDB collection and return it.

    IDs are the deterministic Phase 2 ``chunk_id`` values. Before upserting,
    chunks for each loaded ``source_id`` are deleted, making re-ingestion
    idempotent and replacing stale chunks from older page snapshots.
    """
    collection, _ = _build_collection(cfg, root, chunks, vectors)
    return collection


def _update_shared_manifest(
    cfg: dict[str, Any],
    root: Path,
    vector_block: dict[str, Any],
    *,
    phase_status: str,
) -> None:
    data_dir = _resolve_under(root, cfg["paths"].get("data_dir", "data"))
    manifest_path = data_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    timestamp = vector_block.get("timestamp") or _now_iso()
    manifest["last_run"] = {
        "phase": "vector_store",
        "timestamp": timestamp,
        "status": phase_status,
    }
    manifest["vector_store"] = vector_block
    _write_json_atomic(manifest_path, manifest)


def run_vector_store(cfg: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """Run Phase 4 — index Phase 2 chunks + Phase 3 embeddings in ChromaDB."""
    root = Path(root)
    vs = cfg["vector_store"]
    persist_dir = _resolve_under(root, vs["persist_directory"])
    started = time.perf_counter()
    timestamp = _now_iso()

    def record_failure(message: str) -> dict[str, Any]:
        block = {
            "status": "failed",
            "timestamp": timestamp,
            "collection_name": str(vs.get("collection_name", "")),
            "collection_count": 0,
            "chunk_count": 0,
            "embedding_model": str(cfg.get("embedding", {}).get("model_name", "")),
            "persist_directory": _display_path(persist_dir, root),
            "duration_seconds": round(time.perf_counter() - started, 3),
            "error": message,
            "config_snapshot": copy.deepcopy(vs),
        }
        _update_shared_manifest(cfg, root, block, phase_status="failed")
        return block

    try:
        inputs = load_phase4_inputs(cfg, root)
        chunks = inputs["chunks"]
        vectors = inputs["vectors"]
        embedding_manifest = inputs["embedding_manifest"]

        logger.info(
            "Starting Phase 4 vector store indexing for %d chunks (collection=%s, model=%s)",
            len(chunks),
            vs["collection_name"],
            embedding_manifest.get("embedding_model"),
        )

        collection, stats = _build_collection(cfg, root, chunks, vectors)
        count = int(collection.count())
        if count != len(chunks):
            raise RuntimeError(
                f"Collection count mismatch after upsert: expected {len(chunks)}, got {count}"
            )

        duration = round(time.perf_counter() - started, 3)
        source_counts: dict[str, int] = {}
        for chunk in chunks:
            source_counts[str(chunk["source_id"])] = source_counts.get(str(chunk["source_id"]), 0) + 1

        block = {
            "status": "ok",
            "timestamp": timestamp,
            "collection_name": stats["collection_name"],
            "collection_count": count,
            "chunk_count": len(chunks),
            "embedding_model": str(embedding_manifest.get("embedding_model", "")),
            "embedding_dimension": int(vectors.shape[1]),
            "persist_directory": _display_path(stats["persist_dir"], root),
            "distance": stats["distance"],
            "hnsw_space": stats["space"],
            "chunks_content_hash": inputs["chunks_content_hash"],
            "upsert_batch_size": stats["upsert_batch_size"],
            "upsert_batches": stats["upsert_batches"],
            "stale_sources_removed": stats["stale_sources_removed"],
            "sources": [
                {"source_id": source_id, "chunk_count": count_for_source}
                for source_id, count_for_source in sorted(source_counts.items())
            ],
            "duration_seconds": duration,
            "inputs": {
                "chunks": _display_path(inputs["paths"]["chunks"], root),
                "embeddings": _display_path(inputs["paths"]["embeddings"], root),
                "embedding_records": _display_path(inputs["paths"]["embedding_records"], root),
                "embedding_manifest": _display_path(
                    inputs["paths"]["embedding_manifest"], root
                ),
            },
            "config_snapshot": copy.deepcopy(vs),
        }
        _update_shared_manifest(cfg, root, block, phase_status="ok")
        logger.info(
            "Phase 4 complete: %d chunks indexed in collection %s at %s (duration=%ss)",
            count,
            block["collection_name"],
            block["persist_directory"],
            duration,
        )
        return block
    except Exception as exc:
        message = f"Phase 4 vector store failed: {exc}"
        logger.error(message)
        record_failure(message)
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(message) from exc
