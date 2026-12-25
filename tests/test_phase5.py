"""Tests for Phase 5 — Data Retrieval."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from groww_faq.config import ROOT, load_config, load_sources
from groww_faq.retrieval.query_analysis import analyze_query, normalize_text
from groww_faq.retrieval.retriever import (
    open_collection,
    retrieve,
    sanitize_query_preview,
)

LARGE_SCHEME = "HDFC Large Cap Fund Direct Growth"
FLEXI_SCHEME = "HDFC Flexi Cap Direct Plan Growth"
ELSS_SCHEME = "HDFC ELSS Tax Saver Fund Direct Plan Growth"
MID_SCHEME = "HDFC Mid Cap Fund Direct Growth"
AMC_SCHEME = "HDFC Mutual Fund — AMC Overview"


def _make_cfg(base: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    for key, rel in (
        ("data_dir", "data"),
        ("phase1_dir", "data/phase1_loading"),
        ("phase2_dir", "data/phase2_chunking"),
        ("phase3_dir", "data/phase3_embeddings"),
        ("phase4_dir", "data/phase4_vectorstore"),
        ("phase5_dir", "data/phase5_retrieval"),
    ):
        cfg["paths"][key] = str(base / rel)
    cfg["vector_store"]["persist_directory"] = str(base / "data/phase4_vectorstore/chroma")
    return cfg


def _write_embedding_manifest(base: Path, cfg: dict, model: str | None = None) -> None:
    phase3 = base / "data/phase3_embeddings"
    phase3.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "ok",
        "embedding_model": model or cfg["embedding"]["model_name"],
        "dimension": 4,
        "chunk_count": 97,
    }
    (phase3 / "embedding_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class FakeEmbedder:
    def __init__(self, model_name: str | None = None, dim: int = 4):
        self.model_name = model_name
        self.dim = dim
        self.encoded: list[list[str]] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.encoded.append(list(texts))
        return np.ones((len(texts), self.dim), dtype=np.float32)


def _item(
    chunk_id: str,
    scheme_name: str,
    fact_label: str,
    score: float,
    *,
    text: str | None = None,
    section: str = "Facts",
    source_url: str | None = None,
    fetched_at: str = "2026-12-25T00:00:00Z",
) -> tuple[str, str, dict, float]:
    metadata = {
        "source_id": f"src-{scheme_name.lower().replace(' ', '-')}",
        "source_url": source_url or f"https://groww.in/mutual-funds/{chunk_id}",
        "page_type": "scheme",
        "scheme_name": scheme_name,
        "section": section,
        "fact_label": fact_label,
        "fetched_at": fetched_at,
        "content_sha256": f"sha-{chunk_id}",
    }
    document = text or f"{scheme_name} — {fact_label}: sample value ({chunk_id})."
    return (chunk_id, document, metadata, score)


class FakeCollection:
    name = "groww_mf_faq"

    def __init__(
        self,
        responses: dict[str | None, list[tuple[str, str, dict, float]]] | None = None,
        *,
        count: int = 97,
        space: str = "cosine",
    ):
        self.responses = responses or {}
        self._count = count
        self.configuration = {"hnsw": {"space": space}} if space else None
        self.metadata = {"hnsw:space": space} if space else {}
        self.calls: list[dict] = []

    def count(self) -> int:
        return self._count

    def query(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        where = kwargs.get("where")
        key = where.get("scheme_name") if isinstance(where, dict) else None
        items = self.responses.get(key)
        if items is None:
            items = self.responses.get("__default__", [])
        return {
            "ids": [[item[0] for item in items]],
            "documents": [[item[1] for item in items]],
            "metadatas": [[item[2] for item in items]],
            "distances": [[1.0 - float(item[3]) for item in items]],
        }


def _read_log(base: Path) -> list[dict]:
    path = base / "data/phase5_retrieval/retrieval_log.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_analyze_query_detects_schemes_aliases_and_normalizes_midcap():
    cfg = load_config()
    sources = load_sources(cfg)

    hints = analyze_query("What is the expense ratio of HDFC Midcap Fund?", sources)
    assert hints.scheme_name == MID_SCHEME
    assert hints.schemes == [MID_SCHEME]
    assert hints.fact_hints == ["expense ratio"]
    assert hints.preferred_fact_labels == ["expense_ratio"]
    assert hints.unmapped_fact_hints == []
    assert "mid cap" in hints.matched_aliases
    assert "midcap" not in normalize_text("HDFC Midcap Fund")

    hyphen = analyze_query("Exit load of mid-cap fund?", sources)
    assert hyphen.scheme_name == MID_SCHEME
    assert hyphen.fact_hints == ["exit load"]
    assert hyphen.preferred_fact_labels == ["exit_load"]

    lock = analyze_query("What is the ELSS lock in period?", sources)
    assert lock.scheme_name == ELSS_SCHEME
    assert lock.fact_hints == ["lock-in"]
    assert lock.preferred_fact_labels == ["lock_in"]

    multi_hint = analyze_query(
        "Riskometer and benchmark for HDFC Flexi Cap?", sources
    )
    assert multi_hint.scheme_name == FLEXI_SCHEME
    assert multi_hint.fact_hints == ["riskometer", "benchmark"]
    assert multi_hint.preferred_fact_labels == ["riskometer", "benchmark"]

    sip = analyze_query("SIP details for Large Cap fund", sources)
    assert sip.scheme_name == LARGE_SCHEME
    assert sip.fact_hints == ["sip"]
    assert sip.preferred_fact_labels == ["minimum_sip"]

    amc = analyze_query("What is the AUM of HDFC Mutual Fund?", sources)
    assert amc.scheme_name == AMC_SCHEME
    assert amc.fact_hints == []

    statement = analyze_query("How to download capital-gains statement?", sources)
    assert statement.scheme_name is None
    assert statement.schemes == []
    assert statement.fact_hints == ["statement", "download"]
    assert statement.preferred_fact_labels == []
    assert statement.unmapped_fact_hints == ["statement", "download"]


def test_analyze_query_multiple_schemes_returns_no_filter():
    cfg = load_config()
    sources = load_sources(cfg)

    hints = analyze_query(
        "Compare the expense ratio of HDFC Large Cap and HDFC Flexi Cap", sources
    )
    assert set(hints.schemes) == {LARGE_SCHEME, FLEXI_SCHEME}
    assert hints.scheme_name is None
    assert hints.fact_hints == ["expense ratio"]
    assert hints.preferred_fact_labels == ["expense_ratio"]

    none = analyze_query("Tell me about mutual funds in general", sources)
    assert none.schemes == []
    assert none.scheme_name is None
    assert none.fact_hints == []

    # A query touching the ELSS page and another scheme must not filter either.
    mixed = analyze_query("Compare ELSS lock-in and Mid Cap exit load", sources)
    assert set(mixed.schemes) == {ELSS_SCHEME, MID_SCHEME}
    assert mixed.scheme_name is None
    assert mixed.fact_hints == ["exit load", "lock-in"]


def test_retrieve_filters_by_detected_scheme_dedupes_and_logs(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    query = "What is the expense ratio of HDFC Large Cap Fund?"

    items = [
        _item("c1", LARGE_SCHEME, "expense_ratio", 0.95, section="Fund details"),
        _item("c2", LARGE_SCHEME, "category", 0.85, section="Scheme profile"),
        _item("c3", LARGE_SCHEME, "expense_ratio", 0.83, section="Fund details"),
        _item("c4", LARGE_SCHEME, "rating", 0.80, section="Fund details"),
        _item("c5", LARGE_SCHEME, "scheme_type", 0.75, section="Scheme profile"),
        # Duplicate chunk_id with a lower score should be deduped (higher kept).
        _item("c1", LARGE_SCHEME, "expense_ratio", 0.52, section="Fund details"),
    ]
    collection = FakeCollection({LARGE_SCHEME: items})
    embedder = FakeEmbedder(cfg["embedding"]["model_name"])

    result = retrieve(
        query,
        cfg=cfg,
        root=tmp_path,
        embedder=embedder,
        collection=collection,
        request_id="req_test_001",
    )

    assert embedder.encoded == [[query]]
    assert len(collection.calls) == 1
    call = collection.calls[0]
    assert call["where"] == {"scheme_name": LARGE_SCHEME}
    assert call["n_results"] == cfg["retrieval"]["top_k"]
    assert call["include"] == ["documents", "metadatas", "distances"]
    assert len(call["query_embeddings"]) == 1
    assert len(call["query_embeddings"][0]) == 4

    assert result.gate_passed is True
    assert result.fallback_used is False
    assert result.where_filter == {"scheme_name": LARGE_SCHEME}
    assert result.hints.scheme_name == LARGE_SCHEME
    assert result.hints.fact_hints == ["expense ratio"]
    assert [m.chunk_id for m in result.matches] == ["c1", "c2", "c3", "c4", "c5"]
    assert result.matches[0].chunk_id == "c1"
    assert result.matches[0].score == pytest.approx(0.95)
    assert result.matches[0].source_url == "https://groww.in/mutual-funds/c1"
    assert result.matches[0].scheme_name == LARGE_SCHEME
    assert result.matches[0].fact_label == "expense_ratio"
    assert result.matches[0].fetched_at == "2026-12-25T00:00:00Z"

    # Light hint re-rank: c3 (.83 + .05) overtakes c2 (.85), while non-matching
    # chunks c2/c4 remain selected; scores are unchanged and capped at 4.
    assert [m.chunk_id for m in result.selected] == ["c1", "c3", "c2", "c4"]
    assert result.selected[1].score == pytest.approx(0.83)
    assert result.selected[2].score == pytest.approx(0.85)

    log = _read_log(tmp_path)
    assert len(log) == 1
    record = log[0]
    assert record["request_id"] == "req_test_001"
    assert record["query_preview"] == query
    assert record["detected_scheme"] == LARGE_SCHEME
    assert record["intent"] == "factual"
    assert record["embedding_model"] == cfg["embedding"]["model_name"]
    assert record["collection"] == "groww_mf_faq"
    assert record["top_k"] == cfg["retrieval"]["top_k"]
    assert record["gate_passed"] is True
    assert record["context_chunk_ids"] == ["c1", "c3", "c2", "c4"]
    assert record["fact_hints"] == ["expense ratio"]
    assert len(record["matches"]) == 5
    for logged, match in zip(record["matches"], result.matches):
        assert logged["chunk_id"] == match.chunk_id
        assert logged["score"] == pytest.approx(match.score, abs=1e-6)
        assert logged["source_url"] == match.source_url
        assert logged["scheme_name"] == match.scheme_name
        assert logged["section"] == match.section
        assert logged["fact_label"] == match.fact_label
        assert logged["fetched_at"] == match.fetched_at
    assert record["timestamp"].endswith("Z")


def test_retrieve_retries_once_without_filter_when_filtered_search_is_below_threshold(
    tmp_path,
):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    query = "What is the lock-in period for HDFC ELSS Tax Saver Fund?"

    filtered_items = [
        _item("elss-near", ELSS_SCHEME, "category", 0.30),
        _item("elss-far", ELSS_SCHEME, "rating", 0.20),
    ]
    unfiltered_items = [
        _item("other-lock", LARGE_SCHEME, "lock_in", 0.70, section="Lock-in"),
        _item("other-cat", FLEXI_SCHEME, "category", 0.50),
    ]
    collection = FakeCollection(
        {ELSS_SCHEME: filtered_items, None: unfiltered_items}
    )
    embedder = FakeEmbedder(cfg["embedding"]["model_name"])

    result = retrieve(
        query,
        cfg=cfg,
        root=tmp_path,
        embedder=embedder,
        collection=collection,
        request_id="req_fallback",
    )

    assert len(collection.calls) == 2
    assert collection.calls[0]["where"] == {"scheme_name": ELSS_SCHEME}
    assert "where" not in collection.calls[1]
    assert result.hints.scheme_name == ELSS_SCHEME
    assert result.fallback_used is True
    assert result.where_filter == {"scheme_name": ELSS_SCHEME}
    assert result.gate_passed is True
    assert [m.chunk_id for m in result.selected] == ["other-lock", "other-cat"]
    assert [m.chunk_id for m in result.matches] == [
        "other-lock",
        "other-cat",
        "elss-near",
        "elss-far",
    ]

    record = _read_log(tmp_path)[0]
    assert record["gate_passed"] is True
    assert record["fallback_without_filter"] is True
    assert record["detected_scheme"] == ELSS_SCHEME
    assert record["context_chunk_ids"] == ["other-lock", "other-cat"]
    assert record["matches"][0]["score"] == pytest.approx(0.70, abs=1e-6)


def test_retrieve_gate_false_on_low_scores_and_statement_download_gap(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    embedder = FakeEmbedder(cfg["embedding"]["model_name"])
    threshold = float(cfg["retrieval"]["similarity_threshold"])

    # 1) All matches below threshold -> gate fails, log still written.
    low_collection = FakeCollection(
        {None: [_item("low", ELSS_SCHEME, "category", threshold - 0.05)]}
    )
    low = retrieve(
        "What is the weather in Mumbai?",
        cfg=cfg,
        root=tmp_path,
        embedder=embedder,
        collection=low_collection,
        request_id="req_low",
    )
    assert low.gate_passed is False
    assert low.selected == []
    assert len(low.matches) == 1
    record = _read_log(tmp_path)[-1]
    assert record["request_id"] == "req_low"
    assert record["gate_passed"] is False
    assert record["context_chunk_ids"] == []
    assert len(record["matches"]) == 1

    # 2) Statement/download gap: a high-scoring chunk that never mentions
    #    statement/download must not pass the gate just because it scored > threshold.
    gap_collection = FakeCollection(
        {
            None: [
                _item(
                    "amc-address",
                    AMC_SCHEME,
                    "address",
                    0.70,
                    text="HDFC Mutual Fund — AMC Overview — Address: HDFC House, Mumbai.",
                    section="About HDFC Mutual Fund",
                )
            ]
        }
    )
    statement_query = "How can I download my mutual fund statement?"
    gap = retrieve(
        statement_query,
        cfg=cfg,
        root=tmp_path,
        embedder=embedder,
        collection=gap_collection,
        request_id="req_statement_gap",
    )
    assert gap.matches[0].score > threshold
    assert gap.hints.fact_hints == ["statement", "download"]
    assert gap.hints.unmapped_fact_hints == ["statement", "download"]
    assert gap.gate_passed is False
    assert gap.selected == []
    record = _read_log(tmp_path)[-1]
    assert record["request_id"] == "req_statement_gap"
    assert record["gate_passed"] is False
    assert record["context_chunk_ids"] == []
    assert record["matches"][0]["chunk_id"] == "amc-address"

    # If a chunk genuinely mentions the requested gap terms, it can pass.
    evidence_collection = FakeCollection(
        {
            None: [
                _item(
                    "statement-steps",
                    AMC_SCHEME,
                    "statement",
                    0.70,
                    text="HDFC Mutual Fund — Statement download: steps to download the statement.",
                )
            ]
        }
    )
    evidenced = retrieve(
        statement_query,
        cfg=cfg,
        root=tmp_path,
        embedder=embedder,
        collection=evidence_collection,
        request_id="req_statement_evidence",
    )
    assert evidenced.gate_passed is True
    assert [m.chunk_id for m in evidenced.selected] == ["statement-steps"]

    # 3) Scheme-filtered statement query with only unrelated chunks: filtered search
    #    has no usable chunk, retries once unfiltered, still gate false.
    filtered_gap = FakeCollection(
        {
            ELSS_SCHEME: [
                _item(
                    "elss-category",
                    ELSS_SCHEME,
                    "category",
                    0.80,
                    text="HDFC ELSS Tax Saver Fund Direct Plan Growth — Category: Equity.",
                )
            ],
            None: [
                _item(
                    "amc-address-2",
                    AMC_SCHEME,
                    "address",
                    0.75,
                    text="HDFC Mutual Fund — AMC Overview — Address: HDFC House, Mumbai.",
                )
            ],
        }
    )
    scheme_gap = retrieve(
        "How can I download my statement for HDFC ELSS Tax Saver Fund?",
        cfg=cfg,
        root=tmp_path,
        embedder=embedder,
        collection=filtered_gap,
        request_id="req_scheme_statement_gap",
    )
    assert scheme_gap.hints.scheme_name == ELSS_SCHEME
    assert scheme_gap.fallback_used is True
    assert len(filtered_gap.calls) == 2
    assert scheme_gap.gate_passed is False
    assert scheme_gap.selected == []
    assert scheme_gap.matches[0].score > threshold


def test_retrieve_validation_errors_and_log_redaction(tmp_path):
    cfg = _make_cfg(tmp_path)
    embedder = FakeEmbedder(cfg["embedding"]["model_name"])

    # Persisted model differs from config.yaml -> fail fast, no query, no log.
    _write_embedding_manifest(tmp_path, cfg, model="other/model")
    collection = FakeCollection({None: [_item("c1", LARGE_SCHEME, "expense_ratio", 0.9)]})
    with pytest.raises(RuntimeError, match="Embedding model mismatch"):
        retrieve(
            "What is the expense ratio?",
            cfg=cfg,
            root=tmp_path,
            embedder=embedder,
            collection=collection,
            request_id="req_mismatch",
        )
    assert collection.calls == []
    assert not (tmp_path / "data/phase5_retrieval/retrieval_log.jsonl").exists()

    # Embedder instance differs from configured/persisted model.
    _write_embedding_manifest(tmp_path, cfg)
    bad_embedder = FakeEmbedder("other/embedder-model")
    with pytest.raises(RuntimeError, match="Embedder model mismatch"):
        retrieve(
            "What is the expense ratio?",
            cfg=cfg,
            root=tmp_path,
            embedder=bad_embedder,
            collection=collection,
            request_id="req_bad_embedder",
        )
    assert collection.calls == []

    # Empty collection -> clear setup error (not a not-found result).
    empty_collection = FakeCollection({None: []}, count=0)
    with pytest.raises(RuntimeError, match="empty.*Run ingestion first"):
        retrieve(
            "What is the expense ratio?",
            cfg=cfg,
            root=tmp_path,
            embedder=embedder,
            collection=empty_collection,
            request_id="req_empty",
        )
    assert empty_collection.calls == []

    # Non-cosine collection space -> explicit error.
    l2_collection = FakeCollection({None: []}, space="l2")
    with pytest.raises(RuntimeError, match="Unsupported Chroma distance space"):
        retrieve(
            "What is the expense ratio?",
            cfg=cfg,
            root=tmp_path,
            embedder=embedder,
            collection=l2_collection,
            request_id="req_l2",
        )
    assert l2_collection.calls == []

    # open_collection gives an actionable error when ingestion artifacts are absent.
    missing_cfg = _make_cfg(tmp_path / "missing_store")
    with pytest.raises(RuntimeError, match="Run ingestion first"):
        open_collection(missing_cfg, tmp_path / "missing_store")

    # Defensive log redaction: identifiers in the query never reach the log.
    good_collection = FakeCollection(
        {
            None: [
                _item(
                    "expense",
                    LARGE_SCHEME,
                    "expense_ratio",
                    0.92,
                    text="HDFC Large Cap Fund Direct Growth — Expense ratio: sample value.",
                )
            ]
        }
    )
    pii_query = (
        "My PAN is ABCDE1234F, email user@example.com, phone 9876543210,\n"
        "aadhaar 1234 5678 9012, account 123456789012; what is the expense ratio?"
    )
    result = retrieve(
        pii_query,
        cfg=cfg,
        root=tmp_path,
        embedder=embedder,
        collection=good_collection,
        request_id="req_redact",
    )
    assert result.gate_passed is True

    log_text = (tmp_path / "data/phase5_retrieval/retrieval_log.jsonl").read_text(
        encoding="utf-8"
    )
    for secret in (
        "ABCDE1234F",
        "user@example.com",
        "9876543210",
        "1234 5678 9012",
        "123456789012",
    ):
        assert secret not in log_text
    record = _read_log(tmp_path)[-1]
    assert record["request_id"] == "req_redact"
    assert "\n" not in record["query_preview"]
    assert "[REDACTED_PAN]" in record["query_preview"]
    assert "[REDACTED_EMAIL]" in record["query_preview"]
    assert "[REDACTED_PHONE]" in record["query_preview"]
    assert "[REDACTED_" in record["query_preview"]

    preview = sanitize_query_preview("Line one\nLine two\t" + "x" * 300)
    assert "\n" not in preview
    assert len(preview) <= 200
    assert preview.endswith("…")


def test_retrieve_real_collection_end_to_end(tmp_path):
    from groww_faq.ingestion.embedder import Embedder

    base_cfg = load_config()
    cfg = copy.deepcopy(base_cfg)
    cfg["paths"]["phase3_dir"] = str(ROOT / base_cfg["paths"]["phase3_dir"])
    cfg["paths"]["phase5_dir"] = str(tmp_path / "phase5_retrieval")
    cfg["vector_store"]["persist_directory"] = str(
        ROOT / base_cfg["vector_store"]["persist_directory"]
    )

    embedder = Embedder(cfg, ROOT)
    collection = open_collection(cfg, tmp_path)
    assert collection.count() == 101

    lock = retrieve(
        "What is the lock-in period for HDFC ELSS Tax Saver Fund Direct Plan Growth?",
        cfg=cfg,
        root=tmp_path,
        embedder=embedder,
        collection=collection,
        request_id="req_real_lockin",
    )
    assert lock.gate_passed is True
    assert lock.hints.scheme_name == ELSS_SCHEME
    assert lock.where_filter == {"scheme_name": ELSS_SCHEME}
    assert lock.fallback_used is False
    assert lock.selected
    top = lock.selected[0]
    assert top.fact_label == "lock_in"
    assert top.scheme_name == ELSS_SCHEME
    assert top.source_url == (
        "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth"
    )
    assert top.score >= cfg["retrieval"]["similarity_threshold"]
    assert all(m.scheme_name == ELSS_SCHEME for m in lock.matches)
    assert [m.score for m in lock.matches] == sorted(
        [m.score for m in lock.matches], reverse=True
    )

    statement = retrieve(
        "How can I download my mutual fund statement?",
        cfg=cfg,
        root=tmp_path,
        embedder=embedder,
        collection=collection,
        request_id="req_real_statement",
    )
    assert statement.gate_passed is False
    assert statement.selected == []
    assert statement.hints.fact_hints == ["statement", "download"]

    log_path = tmp_path / "phase5_retrieval/retrieval_log.jsonl"
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [row["request_id"] for row in lines] == [
        "req_real_lockin",
        "req_real_statement",
    ]
    assert lines[0]["gate_passed"] is True
    assert lines[0]["detected_scheme"] == ELSS_SCHEME
    assert lines[1]["gate_passed"] is False
    assert lines[1]["context_chunk_ids"] == []


def test_phase5_saved_retrieval_log_has_expected_records():
    log_path = ROOT / "data/phase5_retrieval/retrieval_log.jsonl"
    assert log_path.exists()
    records = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) >= 10

    required_keys = {
        "request_id",
        "timestamp",
        "query_preview",
        "detected_scheme",
        "intent",
        "embedding_model",
        "collection",
        "top_k",
        "matches",
        "context_chunk_ids",
        "gate_passed",
    }
    cfg = load_config()
    for record in records:
        assert required_keys <= set(record)
        assert record["timestamp"].endswith("Z")
        assert record["embedding_model"] == cfg["embedding"]["model_name"]
        assert record["collection"] == cfg["vector_store"]["collection_name"]
        assert record["top_k"] == cfg["retrieval"]["top_k"]
        assert record["intent"] == "factual"
        match_ids = [m["chunk_id"] for m in record["matches"]]
        assert len(match_ids) == len(set(match_ids))
        for match in record["matches"]:
            assert set(match) >= {
                "chunk_id",
                "score",
                "source_url",
                "scheme_name",
                "section",
                "fact_label",
                "fetched_at",
            }
        assert set(record["context_chunk_ids"]) <= set(match_ids)
        if record["gate_passed"]:
            assert record["context_chunk_ids"]
        else:
            assert record["context_chunk_ids"] == []

    by_request = {record["request_id"]: record for record in records}

    lock = by_request["req_verify_elss_lockin"]
    assert lock["gate_passed"] is True
    assert lock["detected_scheme"] == ELSS_SCHEME
    assert lock["context_chunk_ids"]
    matched = {m["chunk_id"]: m for m in lock["matches"]}
    assert matched[lock["context_chunk_ids"][0]]["fact_label"] == "lock_in"
    assert matched[lock["context_chunk_ids"][0]]["source_url"] == (
        "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth"
    )

    for request_id in (
        "req_verify_statement_short",
        "req_verify_statement_long",
        "req_verify_out_of_corpus",
    ):
        record = by_request[request_id]
        assert record["gate_passed"] is False
        assert record["context_chunk_ids"] == []

    multi = by_request["req_verify_multi_scheme"]
    assert multi["detected_scheme"] is None
    assert set(multi["detected_schemes"]) == {LARGE_SCHEME, FLEXI_SCHEME}
    assert multi["gate_passed"] is True
    assert any(m["fact_label"] == "expense_ratio" for m in multi["matches"])

    amc = by_request["req_verify_amc_aum"]
    assert amc["gate_passed"] is True
    assert amc["detected_scheme"] == AMC_SCHEME
    assert amc["context_chunk_ids"]
