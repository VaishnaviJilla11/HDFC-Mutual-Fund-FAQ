"""Ingestion pipeline orchestrator (Phases 1–4).

Runs loading → chunking → embedding → vector store sequentially, times each
stage, and records stage results plus an overall ``ingest`` status in
``data/manifest.json``. If a stage fails, later stages are skipped and the
manifest records the failed stage.
"""

from __future__ import annotations

import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from groww_faq.config import ROOT, load_config, load_sources
from groww_faq.ingestion.chunker import run_chunking
from groww_faq.ingestion.embedder import run_embedding
from groww_faq.ingestion.fetcher import run_loading
from groww_faq.ingestion.vector_store import run_vector_store
from groww_faq.logging_utils import get_logger

logger = get_logger(__name__)


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _resolve_under(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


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


def _update_manifest(
    cfg: dict[str, Any],
    root: Path,
    ingest_block: dict[str, Any],
    last_run: dict[str, Any],
) -> None:
    """Merge the ingest summary into the shared manifest, preserving stage blocks."""
    data_dir = _resolve_under(root, cfg["paths"].get("data_dir", "data"))
    manifest_path = data_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    manifest["last_run"] = last_run
    manifest["ingest"] = ingest_block
    _write_json_atomic(manifest_path, manifest)


def _record_failure(
    cfg: dict[str, Any],
    root: Path,
    *,
    failed_stage: str,
    error: str,
    timestamp: str,
    duration: float,
    stage_results: dict[str, dict[str, Any]],
) -> None:
    ingest_block = {
        "status": "failed",
        "timestamp": timestamp,
        "failed_stage": failed_stage,
        "error": error,
        "duration_seconds": duration,
        "stages": copy.deepcopy(stage_results),
        "config_snapshot": copy.deepcopy(cfg),
    }
    last_run = {
        "phase": "ingest",
        "timestamp": timestamp,
        "status": "failed",
        "failed_stage": failed_stage,
        "duration_seconds": duration,
    }
    _update_manifest(cfg, root, ingest_block, last_run)


def run_ingest(cfg: dict[str, Any] | None = None, root: Path = ROOT) -> dict[str, Any]:
    """Run the full ingestion pipeline (Phases 1 → 4) and return the ingest block.

    Stops at the first failing stage (including partial loading or sources that
    produced no chunks) so a broken upstream phase never silently produces an
    incomplete or stale vector index.
    """
    cfg = cfg or load_config()
    root = Path(root)
    sources = load_sources(cfg)
    started = time.perf_counter()
    stage_results: dict[str, dict[str, Any]] = {}

    def fail(stage: str, exc: Exception | str) -> None:
        message = f"Ingestion stopped at stage '{stage}': {exc}"
        logger.error(message)
        _record_failure(
            cfg,
            root,
            failed_stage=stage,
            error=str(exc),
            timestamp=_now_iso(),
            duration=round(time.perf_counter() - started, 3),
            stage_results=stage_results,
        )
        raise RuntimeError(message) from (exc if isinstance(exc, Exception) else None)

    logger.info(
        "Starting ingestion pipeline (Phases 1–4) for %d sources", len(sources)
    )

    # Phase 1 — loading -----------------------------------------------------
    stage_started = time.perf_counter()
    try:
        records = run_loading(cfg, sources)
    except Exception as exc:  # noqa: BLE001 - stage failure is recorded in manifest
        fail("loading", exc)
    duration = round(time.perf_counter() - stage_started, 3)
    ok_records = [r for r in records if r.get("status") == "ok"]
    failed_sources = [
        str(r.get("source_id", "unknown"))
        for r in records
        if r.get("status") != "ok"
    ]
    if not records or len(ok_records) != len(sources) or failed_sources:
        fail(
            "loading",
            f"loaded {len(ok_records)}/{len(sources)} sources"
            + (f"; failed: {', '.join(failed_sources)}" if failed_sources else ""),
        )
    stage_results["loading"] = {
        "status": "ok",
        "duration_seconds": duration,
        "source_count": len(sources),
        "ok_count": len(ok_records),
    }

    # Phase 2 — chunking ----------------------------------------------------
    stage_started = time.perf_counter()
    try:
        chunks = run_chunking(cfg, sources)
    except Exception as exc:  # noqa: BLE001
        fail("chunking", exc)
    duration = round(time.perf_counter() - stage_started, 3)
    if not chunks:
        fail("chunking", "Phase 2 produced no chunks")
    chunked_sources = {str(c.get("source_id")) for c in chunks}
    missing_sources = [src.source_id for src in sources if src.source_id not in chunked_sources]
    if missing_sources:
        fail(
            "chunking",
            f"no chunks produced for source(s): {', '.join(missing_sources)}",
        )
    stage_results["chunking"] = {
        "status": "ok",
        "duration_seconds": duration,
        "chunk_count": len(chunks),
        "processed_count": len(chunked_sources),
        "source_count": len(sources),
    }

    # Phase 3 — embedding ---------------------------------------------------
    stage_started = time.perf_counter()
    try:
        embedding_manifest = run_embedding(cfg, root)
    except Exception as exc:  # noqa: BLE001
        fail("embedding", exc)
    duration = round(time.perf_counter() - stage_started, 3)
    if not embedding_manifest or embedding_manifest.get("status") != "ok":
        fail("embedding", "Phase 3 did not report status=ok")
    embedded_count = int(embedding_manifest.get("chunk_count", 0))
    if embedded_count != len(chunks):
        fail(
            "embedding",
            f"embedded {embedded_count} chunks but Phase 2 produced {len(chunks)}",
        )
    stage_results["embedding"] = {
        "status": "ok",
        "duration_seconds": duration,
        "embedding_model": embedding_manifest.get("embedding_model"),
        "dimension": embedding_manifest.get("dimension"),
        "chunk_count": embedded_count,
    }

    # Phase 4 — vector store ------------------------------------------------
    stage_started = time.perf_counter()
    try:
        vector_block = run_vector_store(cfg, root)
    except Exception as exc:  # noqa: BLE001
        fail("vector_store", exc)
    duration = round(time.perf_counter() - stage_started, 3)
    if not vector_block or vector_block.get("status") != "ok":
        fail("vector_store", "Phase 4 did not report status=ok")
    collection_count = int(vector_block.get("collection_count", 0))
    if collection_count != len(chunks):
        fail(
            "vector_store",
            f"collection has {collection_count} chunks but Phase 2 produced {len(chunks)}",
        )
    stage_results["vector_store"] = {
        "status": "ok",
        "duration_seconds": duration,
        "collection_name": vector_block.get("collection_name"),
        "collection_count": collection_count,
    }

    total_duration = round(time.perf_counter() - started, 3)
    timestamp = _now_iso()
    ingest_block = {
        "status": "ok",
        "timestamp": timestamp,
        "duration_seconds": total_duration,
        "stages": copy.deepcopy(stage_results),
        "counts": {
            "sources": len(sources),
            "chunks": len(chunks),
            "embeddings": int(embedding_manifest.get("chunk_count", 0)),
            "collection_count": collection_count,
        },
        "config_snapshot": copy.deepcopy(cfg),
    }
    last_run = {
        "phase": "ingest",
        "timestamp": timestamp,
        "status": "ok",
        "duration_seconds": total_duration,
    }
    _update_manifest(cfg, root, ingest_block, last_run)
    logger.info(
        "Ingestion pipeline complete: %d sources → %d chunks → %d indexed in %ss",
        len(sources),
        len(chunks),
        collection_count,
        total_duration,
    )
    return ingest_block
