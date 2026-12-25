"""Phase 5 — Data Retrieval.

Embeds a sanitized factual query with the same :class:`Embedder`/model used for
ingestion, searches the Phase 4 ChromaDB collection (optionally filtered by a
confidently detected scheme), applies the similarity threshold + light fact-hint
re-rank, and appends one record per query to
``data/phase5_retrieval/retrieval_log.jsonl`` regardless of gate outcome.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from groww_faq.config import ROOT, Source, load_sources
from groww_faq.logging_utils import get_logger
from groww_faq.retrieval.query_analysis import QueryHints, analyze_query

logger = get_logger(__name__)

# Light ordering bonus for chunks whose fact_label matches an explicit fact hint.
# Similarity scores themselves are never changed; non-matching chunks stay eligible.
FACT_HINT_BOOST = 0.05

# Explicit hints with no fact_label in the current corpus (statement/download
# gap). A candidate must mention the hint term itself to pass the gate, so
# unrelated chunks above threshold (e.g. boosted by an AMC name) cannot ground
# an answer to a statement/download question.
UNMAPPED_HINT_EVIDENCE: dict[str, tuple[str, ...]] = {
    "statement": ("statement",),
    "download": ("download",),
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)
_AADHAAR_RE = re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[-\s]?)?[6-9]\d{4}[-\s]?\d{5}(?!\d)")
_LONG_NUMBER_RE = re.compile(r"(?<!\d)\d{9,}(?!\d)")


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _resolve_under(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def sanitize_query_preview(query: str, max_chars: int = 200) -> str:
    """Collapse whitespace, defensively mask identifier-shaped tokens, truncate.

    Phase 6 performs PII detection before retrieval; this is a defensive
    guarantee that the retrieval log never stores an obvious raw identifier.
    """
    text = "".join(ch if (ch >= " " and ch != "\x7f") else " " for ch in str(query))
    text = re.sub(r"\s+", " ", text).strip()
    text = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = _PAN_RE.sub("[REDACTED_PAN]", text)
    text = _AADHAAR_RE.sub("[REDACTED_AADHAAR]", text)
    text = _PHONE_RE.sub("[REDACTED_PHONE]", text)
    text = _LONG_NUMBER_RE.sub("[REDACTED_NUMBER]", text)
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


@dataclass
class Match:
    """One retrieved chunk, with cosine similarity derived from distance."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0

    def _meta(self, key: str) -> str:
        value = self.metadata.get(key, "")
        return "" if value is None else str(value)

    @property
    def source_id(self) -> str:
        return self._meta("source_id")

    @property
    def source_url(self) -> str:
        return self._meta("source_url")

    @property
    def page_type(self) -> str:
        return self._meta("page_type")

    @property
    def scheme_name(self) -> str:
        return self._meta("scheme_name")

    @property
    def section(self) -> str:
        return self._meta("section")

    @property
    def fact_label(self) -> str:
        return self._meta("fact_label")

    @property
    def fetched_at(self) -> str:
        return self._meta("fetched_at")

    @property
    def content_sha256(self) -> str:
        return self._meta("content_sha256")

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "score": round(float(self.score), 6),
            "source_url": self.source_url,
            "scheme_name": self.scheme_name,
            "section": self.section,
            "fact_label": self.fact_label,
            "fetched_at": self.fetched_at,
        }


@dataclass
class RetrievalResult:
    """Outcome of one retrieval call (also appended to the retrieval log)."""

    matches: list[Match]
    selected: list[Match]
    gate_passed: bool
    hints: QueryHints
    request_id: str = ""
    fallback_used: bool = False
    where_filter: dict[str, str] | None = None


def validate_embedding_manifest(
    cfg: dict[str, Any], root: Path = ROOT
) -> dict[str, Any]:
    """Check the persisted Phase 3 model matches config.yaml; fail fast otherwise."""
    root = Path(root)
    manifest_path = (
        _resolve_under(root, cfg["paths"]["phase3_dir"]) / "embedding_manifest.json"
    )
    if not manifest_path.exists():
        raise RuntimeError(
            f"Embedding manifest not found at {manifest_path}. Ingestion has not been "
            "run. Run: python -m groww_faq.cli ingest"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Could not read embedding manifest at {manifest_path}: {exc}. "
            "Re-run ingestion: python -m groww_faq.cli ingest"
        ) from exc
    if not isinstance(manifest, dict):
        raise RuntimeError(
            f"Embedding manifest at {manifest_path} is not a JSON object. "
            "Re-run ingestion: python -m groww_faq.cli ingest"
        )

    configured_model = str(cfg["embedding"]["model_name"])
    persisted_model = manifest.get("embedding_model")
    if persisted_model != configured_model:
        raise RuntimeError(
            f"Embedding model mismatch: config.yaml specifies {configured_model!r} but "
            f"the persisted embedding manifest used {persisted_model!r}. Re-run "
            "ingestion: python -m groww_faq.cli ingest"
        )
    if manifest.get("status") != "ok":
        raise RuntimeError(
            f"Embedding manifest at {manifest_path} has status "
            f"{manifest.get('status')!r}. Re-run ingestion: python -m groww_faq.cli ingest"
        )
    return manifest


def open_collection(cfg: dict[str, Any], root: Path = ROOT) -> Any:
    """Open the Phase 4 ChromaDB collection, failing clearly if not ingested yet."""
    import chromadb
    from chromadb.config import Settings

    vs = cfg["vector_store"]
    persist_dir = _resolve_under(Path(root), vs["persist_directory"])
    collection_name = str(vs["collection_name"])
    if not persist_dir.exists():
        raise RuntimeError(
            f"ChromaDB store not found at {persist_dir}. Run ingestion first: "
            "python -m groww_faq.cli ingest"
        )
    try:
        client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        collection = client.get_collection(collection_name)
    except Exception as exc:  # noqa: BLE001 - missing collection surfaces as error
        raise RuntimeError(
            f"ChromaDB collection {collection_name!r} not available at {persist_dir}. "
            "Run ingestion first: python -m groww_faq.cli ingest"
        ) from exc
    if int(collection.count()) == 0:
        raise RuntimeError(
            f"ChromaDB collection {collection_name!r} is empty. Run ingestion first: "
            "python -m groww_faq.cli ingest"
        )
    return collection


def _collection_space(collection: Any, cfg: dict[str, Any]) -> str:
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
    return str(cfg.get("vector_store", {}).get("distance", "cosine"))


def _distance_to_similarity(distance: float, space: str) -> float:
    if space in {"cosine", "ip"}:
        # For normalized vectors, cosine and inner-product Chroma distances are
        # both 1 - similarity.
        return 1.0 - float(distance)
    raise RuntimeError(
        f"Unsupported Chroma distance space {space!r}; retrieval expects cosine "
        "similarity. Re-index with vector_store.distance=cosine: "
        "python -m groww_faq.cli ingest"
    )


def _first_batch(raw: Any, key: str) -> list[Any]:
    if not isinstance(raw, dict):
        return []
    value = raw.get(key)
    if not value:
        return []
    first = value[0] if isinstance(value, (list, tuple)) else value
    if first is None:
        return []
    return list(first)


def _dedupe_matches(matches: list[Match]) -> list[Match]:
    best: dict[str, Match] = {}
    for match in matches:
        existing = best.get(match.chunk_id)
        if existing is None or match.score > existing.score:
            best[match.chunk_id] = match
    return sorted(best.values(), key=lambda m: (-m.score, m.chunk_id))


def _query_matches(
    collection: Any,
    query_vector: np.ndarray,
    top_k: int,
    where: dict[str, Any] | None,
    space: str,
) -> list[Match]:
    kwargs: dict[str, Any] = {
        "query_embeddings": [np.asarray(query_vector, dtype=np.float32).tolist()],
        "n_results": top_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where is not None:
        kwargs["where"] = where

    raw = collection.query(**kwargs)
    ids = _first_batch(raw, "ids")
    documents = _first_batch(raw, "documents")
    metadatas = _first_batch(raw, "metadatas")
    distances = _first_batch(raw, "distances")

    matches: list[Match] = []
    for idx, chunk_id in enumerate(ids):
        document = documents[idx] if idx < len(documents) else ""
        metadata = metadatas[idx] if idx < len(metadatas) else {}
        distance = distances[idx] if idx < len(distances) else 0.0
        matches.append(
            Match(
                chunk_id=str(chunk_id),
                text="" if document is None else str(document),
                metadata=dict(metadata) if isinstance(metadata, dict) else {},
                score=_distance_to_similarity(distance, space),
            )
        )
    return _dedupe_matches(matches)


def _supports_unmapped_hints(text: str, hints: list[str]) -> bool:
    lowered = text.lower()
    for hint in hints:
        terms = UNMAPPED_HINT_EVIDENCE.get(hint)
        if not terms or not any(term in lowered for term in terms):
            return False
    return True


def _passing_matches(
    matches: list[Match], threshold: float, hints: QueryHints
) -> list[Match]:
    passing = [match for match in matches if match.score >= threshold]
    if hints.unmapped_fact_hints:
        passing = [
            match
            for match in passing
            if _supports_unmapped_hints(match.text, hints.unmapped_fact_hints)
        ]
    return passing


def _rerank_selected(
    passing: list[Match], hints: QueryHints, max_context: int
) -> list[Match]:
    preferred = set(hints.preferred_fact_labels)

    def sort_key(match: Match) -> tuple[float, str]:
        bonus = FACT_HINT_BOOST if match.fact_label in preferred else 0.0
        return (-(match.score + bonus), match.chunk_id)

    return sorted(passing, key=sort_key)[:max_context]


def _append_retrieval_log(
    root: Path, cfg: dict[str, Any], record: dict[str, Any]
) -> Path:
    phase5_dir = _resolve_under(root, cfg["paths"].get("phase5_dir", "data/phase5_retrieval"))
    phase5_dir.mkdir(parents=True, exist_ok=True)
    log_path = phase5_dir / "retrieval_log.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return log_path


def retrieve(
    query: str,
    *,
    cfg: dict[str, Any],
    root: Path = ROOT,
    embedder: Any,
    collection: Any,
    request_id: str,
    intent: str = "factual",
    sources: list[Source] | None = None,
) -> RetrievalResult:
    """Retrieve grounded chunks for a sanitized query and append the retrieval log."""
    root = Path(root)
    embedding_model = str(cfg["embedding"]["model_name"])
    validate_embedding_manifest(cfg, root)

    embedder_model = getattr(embedder, "model_name", None)
    if embedder_model is not None and str(embedder_model) != embedding_model:
        raise RuntimeError(
            f"Embedder model mismatch: embedder uses {embedder_model!r} but config.yaml "
            f"specifies {embedding_model!r}. Use the configured Embedder and re-run "
            "ingestion if needed: python -m groww_faq.cli ingest"
        )

    try:
        collection_count = int(collection.count())
    except Exception:  # noqa: BLE001 - optional check for lightweight fakes
        collection_count = None
    if collection_count == 0:
        raise RuntimeError(
            f"ChromaDB collection {getattr(collection, 'name', '')!r} is empty. "
            "Run ingestion first: python -m groww_faq.cli ingest"
        )

    space = _collection_space(collection, cfg)
    if space not in {"cosine", "ip"}:
        raise RuntimeError(
            f"Unsupported Chroma distance space {space!r}; retrieval expects cosine "
            "similarity. Re-index with vector_store.distance=cosine: "
            "python -m groww_faq.cli ingest"
        )

    retrieval_cfg = cfg.get("retrieval", {})
    top_k = int(retrieval_cfg.get("top_k", 5))
    max_context = int(retrieval_cfg.get("max_context_chunks", 4))
    threshold = float(retrieval_cfg.get("similarity_threshold", 0.35))
    if top_k <= 0:
        raise ValueError("retrieval.top_k must be >= 1")
    if max_context <= 0:
        raise ValueError("retrieval.max_context_chunks must be >= 1")

    source_list = list(sources) if sources is not None else load_sources(cfg)
    hints = analyze_query(query, source_list)

    enable_filter = bool(retrieval_cfg.get("enable_metadata_filter", True))
    where: dict[str, str] | None = (
        {"scheme_name": hints.scheme_name}
        if (hints.scheme_name and enable_filter)
        else None
    )

    encoded = np.asarray(embedder.encode([query]), dtype=np.float32)
    if encoded.ndim != 2 or encoded.shape[0] != 1 or encoded.shape[1] <= 0:
        raise RuntimeError(
            f"Embedder returned unexpected shape {tuple(encoded.shape)} for one query"
        )
    query_vector = encoded[0]

    primary = _query_matches(collection, query_vector, top_k, where, space)
    fallback_used = False
    candidates = primary
    if where is not None and not _passing_matches(primary, threshold, hints):
        fallback_used = True
        unfiltered = _query_matches(collection, query_vector, top_k, None, space)
        candidates = _dedupe_matches([*primary, *unfiltered])
        logger.info(
            "Filtered retrieval found no usable chunk (request_id=%s); retried once "
            "without the scheme filter",
            request_id,
        )

    matches = candidates[:top_k]
    passing = _passing_matches(matches, threshold, hints)
    selected = _rerank_selected(passing, hints, max_context)
    gate_passed = len(selected) > 0

    collection_name = str(
        getattr(collection, "name", cfg.get("vector_store", {}).get("collection_name", ""))
    )
    record: dict[str, Any] = {
        "request_id": request_id,
        "timestamp": _now_iso(),
        "query_preview": sanitize_query_preview(query),
        "detected_scheme": hints.scheme_name,
        "intent": intent,
        "embedding_model": embedding_model,
        "collection": collection_name,
        "top_k": top_k,
        "matches": [match.to_log_dict() for match in matches],
        "context_chunk_ids": [match.chunk_id for match in selected],
        "gate_passed": gate_passed,
        # Extra diagnostics for stage visibility / later evaluation.
        "detected_schemes": list(hints.schemes),
        "fact_hints": list(hints.fact_hints),
        "threshold": threshold,
        "fallback_without_filter": fallback_used,
    }
    _append_retrieval_log(root, cfg, record)

    logger.info(
        "Retrieval request_id=%s detected_scheme=%s matches=%d selected=%d gate_passed=%s",
        request_id,
        hints.scheme_name,
        len(matches),
        len(selected),
        gate_passed,
    )
    return RetrievalResult(
        matches=matches,
        selected=selected,
        gate_passed=gate_passed,
        hints=hints,
        request_id=request_id,
        fallback_used=fallback_used,
        where_filter=where,
    )
