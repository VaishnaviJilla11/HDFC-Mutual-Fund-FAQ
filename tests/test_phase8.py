"""Tests for Phase 8 — Golden-set evaluation, sample Q&A, and deliverables."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from groww_faq import cli as cli_mod
from groww_faq import evaluation as evaluation_mod
from groww_faq.config import ROOT, approved_urls, load_config, load_sources
from groww_faq.evaluation import (
    PII_QUERY_PLACEHOLDER,
    SAMPLE_QA_MAX,
    SAMPLE_QA_MIN,
    DeterministicMockProvider,
    EvaluationError,
    aggregate_results,
    assess_result,
    build_targets,
    evaluate,
    load_golden_set,
    run_evaluation,
)
from groww_faq.generation.prompts import build_user_prompt
from groww_faq.generation.service import Answer
from groww_faq.guardrails import refusals
from groww_faq.guardrails.pii import PAN_RE

GOLDEN_PATH = ROOT / "data" / "phase7_evaluation" / "golden_set.jsonl"
EVAL_RESULTS_PATH = ROOT / "data" / "phase7_evaluation" / "eval_results.json"
SAMPLE_QA_PATH = ROOT / "data" / "phase7_evaluation" / "sample_qa.md"
CHUNKS_PATH = ROOT / "data" / "phase2_chunking" / "chunks.jsonl"

SOURCES = load_sources(load_config())
APPROVED = approved_urls(SOURCES)
CFG = load_config()

ALL_LLM_ENV = (
    "LLM_PROVIDER",
    "GROQ_API_KEY",
    "GROQ_MODEL_ID",
    "GEMINI_API_KEY",
    "GEMINI_MODEL_ID",
    "OPENAI_API_KEY",
    "OPENAI_MODEL_ID",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL_ID",
    "MISTRAL_API_KEY",
    "MISTRAL_MODEL_ID",
)

# Subset of the real golden set covering every route/category family for the
# fake-collection integration test (22 queries >= the 20-query minimum).
MINI_GOLDEN_IDS = (
    "g01",
    "g03",
    "g09",
    "g12",
    "g15",
    "g18",
    "g19",
    "g20",
    "g21",
    "g22",
    "g23",
    "g24",
    "g25",
    "g26",
    "g27",
    "g28",
    "g29",
    "g30",
    "g31",
    "g32",
    "g33",
    "g34",
)


@pytest.fixture(autouse=True)
def _clear_llm_env(monkeypatch):
    for name in ALL_LLM_ENV:
        monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------------------
# Shared helpers / fakes
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").casefold()).strip()


CHUNKS = _read_jsonl(CHUNKS_PATH)


def _first_chunk(fact_label: str, *, scheme_name: str | None = None) -> dict[str, Any]:
    for chunk in CHUNKS:
        if chunk.get("fact_label") != fact_label:
            continue
        if scheme_name is not None and chunk.get("scheme_name") != scheme_name:
            continue
        return chunk
    raise AssertionError(f"No chunk with fact_label={fact_label!r}")


def _scheme_chunks(
    scheme_name: str, labels: list[tuple[str, float]]
) -> list[tuple[str, str, dict[str, Any], float]]:
    items = []
    for fact_label, score in labels:
        chunk = _first_chunk(fact_label, scheme_name=scheme_name)
        metadata = {
            "source_id": chunk["source_id"],
            "source_url": chunk["source_url"],
            "page_type": chunk["page_type"],
            "scheme_name": chunk["scheme_name"],
            "section": chunk["section"],
            "fact_label": chunk["fact_label"],
            "fetched_at": chunk["fetched_at"],
            "content_sha256": chunk["content_sha256"],
        }
        items.append((chunk["chunk_id"], chunk["text"], metadata, score))
    return items


class _FakeEmbedder:
    def __init__(self, model_name: str, dim: int = 4):
        self.model_name = model_name
        self.dim = dim
        self.last_text = ""
        self.calls = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        self.last_text = texts[0] if texts else ""
        return np.ones((len(texts), self.dim), dtype=np.float32)


class _FakeCollection:
    name = "groww_mf_faq"

    def __init__(
        self,
        *,
        embedder: _FakeEmbedder,
        by_scheme: dict[str, list[tuple[str, str, dict[str, Any], float]]],
        by_query: dict[str, list[tuple[str, str, dict[str, Any], float]]],
        default: list[tuple[str, str, dict[str, Any], float]],
    ):
        self.embedder = embedder
        self.by_scheme = by_scheme
        self.by_query = by_query
        self.default = default
        self.configuration = {"hnsw": {"space": "cosine"}}
        self.calls: list[dict[str, Any]] = []

    def count(self) -> int:
        return 97

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        where = kwargs.get("where")
        query = self.embedder.last_text
        items: list[tuple[str, str, dict[str, Any], float]] | None = None
        if not isinstance(where, dict) and query in self.by_query:
            items = self.by_query[query]
        elif isinstance(where, dict):
            items = self.by_scheme.get(str(where.get("scheme_name", "")))
        if items is None:
            items = self.default
        return {
            "ids": [[item[0] for item in items]],
            "documents": [[item[1] for item in items]],
            "metadatas": [[item[2] for item in items]],
            "distances": [[1.0 - float(item[3]) for item in items]],
        }


def _make_cfg(base: Path) -> dict[str, Any]:
    cfg = copy.deepcopy(CFG)
    for key, rel in (
        ("data_dir", "data"),
        ("phase1_dir", "data/phase1_loading"),
        ("phase2_dir", "data/phase2_chunking"),
        ("phase3_dir", "data/phase3_embeddings"),
        ("phase4_dir", "data/phase4_vectorstore"),
        ("phase5_dir", "data/phase5_retrieval"),
        ("phase6_dir", "data/phase6_generation"),
        ("phase7_dir", "data/phase7_evaluation"),
    ):
        cfg["paths"][key] = str(base / rel)
    cfg["vector_store"]["persist_directory"] = str(base / "data/phase4_vectorstore/chroma")
    # Pin retrieval/generation settings so the test does not depend on tuning.
    cfg["retrieval"] = {
        "top_k": 5,
        "max_context_chunks": 4,
        "similarity_threshold": 0.40,
        "enable_metadata_filter": True,
    }
    cfg["guardrails"] = {"education_url": "", "factsheet_url_template": ""}
    cfg["llm"] = {**cfg.get("llm", {}), "provider": "groq", "temperature": 0.0, "max_output_tokens": 220}
    return cfg


def _write_mini_workspace(
    base: Path,
) -> tuple[dict[str, Any], Path, _FakeEmbedder, _FakeCollection]:
    cfg = _make_cfg(base)
    phase3 = base / "data" / "phase3_embeddings"
    phase3.mkdir(parents=True, exist_ok=True)
    (phase3 / "embedding_manifest.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "embedding_model": cfg["embedding"]["model_name"],
                "dimension": 4,
                "chunk_count": 97,
            }
        ),
        encoding="utf-8",
    )

    golden_all = _read_jsonl(GOLDEN_PATH)
    by_id = {row["id"]: row for row in golden_all}
    mini = [copy.deepcopy(by_id[item_id]) for item_id in MINI_GOLDEN_IDS]
    golden_path = base / "golden_set_mini.jsonl"
    golden_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in mini) + "\n",
        encoding="utf-8",
    )

    large = _scheme_chunks(
        "HDFC Large Cap Fund Direct Growth",
        [("expense_ratio", 0.95), ("benchmark", 0.93), ("scheme_type", 0.91), ("nav", 0.89)],
    )
    flexi = _scheme_chunks(
        "HDFC Flexi Cap Direct Plan Growth",
        [("expense_ratio", 0.95), ("exit_load", 0.93), ("riskometer", 0.91), ("benchmark", 0.89)],
    )
    mid = _scheme_chunks(
        "HDFC Mid Cap Fund Direct Growth",
        [("minimum_sip", 0.95), ("expense_ratio", 0.93), ("riskometer", 0.91), ("benchmark", 0.89)],
    )
    elss = _scheme_chunks(
        "HDFC ELSS Tax Saver Fund Direct Plan Growth",
        [("lock_in", 0.95), ("scheme_type", 0.93), ("expense_ratio", 0.91), ("minimum_sip", 0.89)],
    )
    amc = _scheme_chunks(
        "HDFC Mutual Fund — AMC Overview",
        [("aum", 0.95), ("ceo", 0.93), ("scheme_count", 0.91), ("fund_list_entry", 0.89)],
    )

    embedder = _FakeEmbedder(str(cfg["embedding"]["model_name"]))
    mini_by_id = {row["id"]: row for row in mini}
    collection = _FakeCollection(
        embedder=embedder,
        by_scheme={
            "HDFC Large Cap Fund Direct Growth": large,
            "HDFC Flexi Cap Direct Plan Growth": flexi,
            "HDFC Mid Cap Fund Direct Growth": mid,
            "HDFC ELSS Tax Saver Fund Direct Plan Growth": elss,
            "HDFC Mutual Fund — AMC Overview": amc,
        },
        by_query={
            mini_by_id["g18"]["query"]: [],
            mini_by_id["g19"]["query"]: [],
            mini_by_id["g28"]["query"]: [],
            mini_by_id["g29"]["query"]: large,
        },
        default=[],
    )
    return cfg, golden_path, embedder, collection


def _run_mini_evaluation(
    base: Path,
    *,
    mock_llm: bool = True,
    provider: Any = None,
    pre_generation_text: str | None = None,
) -> dict[str, Any]:
    cfg, golden_path, embedder, collection = _write_mini_workspace(base)
    if pre_generation_text is not None:
        log = base / "data" / "phase6_generation" / "generation_log.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(pre_generation_text, encoding="utf-8")
    return run_evaluation(
        mock_llm=mock_llm,
        provider=provider,
        golden_set_path=golden_path,
        output_dir=base / "data" / "phase7_evaluation",
        cfg=cfg,
        root=base,
        sources=SOURCES,
        embedder=embedder,
        collection=collection,
        run_id="testrun",
    )


# ---------------------------------------------------------------------------
# Golden set validation and grounding
# ---------------------------------------------------------------------------


def test_golden_set_schema_routes_sample_mix_and_chunk_grounding():
    golden = load_golden_set(GOLDEN_PATH, approved=APPROVED)
    assert len(golden) >= 20
    assert len({item["id"] for item in golden}) == len(golden)

    routes = {item["expected_route"] for item in golden}
    assert routes == {"answer", "refusal", "pii_refusal", "not_found"}

    categories = {item["category"] for item in golden}
    for expected_category in (
        "expense_ratio",
        "exit_load",
        "minimum_sip",
        "lock_in",
        "riskometer",
        "benchmark",
        "statement",
        "advice",
        "portfolio",
        "performance",
        "pii",
        "out_of_corpus",
        "ambiguous",
        "out_of_scope",
    ):
        assert expected_category in categories

    flagged = [item for item in golden if item["include_in_sample_qa"]]
    assert SAMPLE_QA_MIN <= len(flagged) <= SAMPLE_QA_MAX
    flagged_routes = {item["expected_route"] for item in flagged}
    assert "answer" in flagged_routes
    assert "refusal" in flagged_routes
    assert "not_found" in flagged_routes
    # Synthetic-PII test inputs are never exported in sample_qa.md.
    assert all(item["category"] != "pii" for item in flagged)

    chunks_by_url: dict[str, list[dict[str, Any]]] = {}
    for chunk in CHUNKS:
        chunks_by_url.setdefault(chunk["source_url"], []).append(chunk)

    fact_checked = 0
    for item in golden:
        if item["expected_source_url"]:
            assert item["expected_source_url"] in APPROVED, item["id"]
        if item["expected_route"] == "answer" and item["expected_source_url"]:
            assert item["expected_source_url"] in chunks_by_url, item["id"]
        elif item["expected_route"] in {"pii_refusal"}:
            assert item["expected_source_url"] == "", item["id"]
        if item["expected_route"] == "not_found":
            assert item["expected_fact"] is None, item["id"]
        if item["expected_fact"] is not None:
            fact_checked += 1
            source_chunks = chunks_by_url.get(item["expected_source_url"], [])
            assert any(
                _norm(item["expected_fact"]) in _norm(chunk["text"])
                for chunk in source_chunks
            ), f"{item['id']}: expected_fact not found in source chunks"

    assert fact_checked >= 15
    assert sum(1 for item in golden if item["category"] == "pii") == 2


def test_load_golden_set_rejects_invalid_records(tmp_path: Path):
    base_row = _read_jsonl(GOLDEN_PATH)[0]

    def _load(rows: list[dict[str, Any]], **kwargs: Any):
        path = tmp_path / "golden.jsonl"
        path.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8",
        )
        return load_golden_set(path, **kwargs)

    # Under 20 queries.
    with pytest.raises(EvaluationError, match="at least 20"):
        _load([base_row], approved=APPROVED)

    # Missing required field.
    missing = copy.deepcopy(base_row)
    del missing["category"]
    with pytest.raises(EvaluationError, match="missing required field"):
        _load([missing], approved=APPROVED)

    # Duplicate ids.
    with pytest.raises(EvaluationError, match="Duplicate golden-set id"):
        _load([base_row, copy.deepcopy(base_row)], approved=APPROVED)

    # Non-official URL.
    bad_url = copy.deepcopy(base_row)
    bad_url["expected_source_url"] = "https://evil.example/mutual-fund"
    with pytest.raises(EvaluationError, match="official"):
        _load([bad_url], approved=APPROVED)

    # Official groww.in URL that is not in the approved five-page allowlist.
    unapproved = copy.deepcopy(base_row)
    unapproved["expected_source_url"] = "https://groww.in/mutual-funds/some-other-fund"
    with pytest.raises(EvaluationError, match="approved source allowlist"):
        _load([unapproved], approved=APPROVED)

    # Invalid route.
    bad_route = copy.deepcopy(base_row)
    bad_route["expected_route"] = "guess"
    with pytest.raises(EvaluationError, match="invalid expected_route"):
        _load([bad_route], approved=APPROVED)


# ---------------------------------------------------------------------------
# Deterministic mock provider
# ---------------------------------------------------------------------------


def _prompt_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        "text": chunk["text"],
        "source_url": chunk["source_url"],
        "scheme_name": chunk["scheme_name"],
        "section": chunk["section"],
        "fact_label": chunk["fact_label"],
        "fetched_at": chunk["fetched_at"],
    }


def test_deterministic_mock_provider_selects_grounded_chunk_and_returns_valid_json():
    scheme_count = _first_chunk("scheme_count")
    fund_entry = _first_chunk("fund_list_entry")
    ceo = _first_chunk("ceo")
    provider = DeterministicMockProvider()
    assert provider.provider == "mock_deterministic"
    assert provider.model == "mock_context_extractor"

    # Plural "schemes" in the question must still prefer fact_label scheme_count
    # over the long, repetitive fund-list boilerplate.
    prompt = build_user_prompt(
        "How many schemes does HDFC Mutual Fund offer?",
        [_prompt_chunk(scheme_count), _prompt_chunk(fund_entry), _prompt_chunk(ceo)],
    )
    result = provider.generate("system", prompt, temperature=0.0, max_output_tokens=220)
    assert isinstance(result.text, str)
    payload = json.loads(result.text)
    assert payload == {
        "route": "answer",
        "answer": scheme_count["text"],
        "citation_url": scheme_count["source_url"],
        "last_updated": scheme_count["fetched_at"][:10],
    }
    assert result.provider == "mock_deterministic"
    assert result.model == "mock_context_extractor"
    assert result.latency_ms == 0

    # A different question over the same context selects the CEO chunk.
    prompt_ceo = build_user_prompt(
        "Who is the CEO of HDFC Mutual Fund?",
        [_prompt_chunk(scheme_count), _prompt_chunk(fund_entry), _prompt_chunk(ceo)],
    )
    payload_ceo = json.loads(
        provider.generate("system", prompt_ceo, temperature=0.0, max_output_tokens=220).text
    )
    assert payload_ceo["answer"] == ceo["text"]
    assert payload_ceo["citation_url"] == ceo["source_url"]


def test_deterministic_mock_provider_returns_not_found_without_context():
    provider = DeterministicMockProvider()
    prompt = build_user_prompt("What is the expense ratio?", [])
    payload = json.loads(
        provider.generate("system", prompt, temperature=0.0, max_output_tokens=220).text
    )
    assert payload == {
        "route": "not_found",
        "answer": "",
        "citation_url": "",
        "last_updated": "",
    }


# ---------------------------------------------------------------------------
# Per-answer assessment, aggregation, and targets
# ---------------------------------------------------------------------------


def _golden_by_id() -> dict[str, dict[str, Any]]:
    return {item["id"]: item for item in load_golden_set(GOLDEN_PATH, approved=APPROVED)}


def _chunk_for_fact(item: dict[str, Any]) -> dict[str, Any]:
    for chunk in CHUNKS:
        if chunk["source_url"] == item["expected_source_url"] and _norm(
            item["expected_fact"]
        ) in _norm(chunk["text"]):
            return chunk
    raise AssertionError(f"No chunk grounds expected_fact for {item['id']}")


def _answer_from_chunk(item: dict[str, Any], chunk: dict[str, Any]) -> Answer:
    url = chunk["source_url"]
    date = chunk["fetched_at"][:10]
    body = chunk["text"]
    rendered = f"{body} [Source]({url})\n\nLast updated from sources: {date}"
    return Answer(
        route="answer",
        body=body,
        rendered=rendered,
        citation_url=url,
        last_updated=date,
        intent="factual",
        provider="mock_deterministic",
        model="mock_context_extractor",
        request_id=f"req_{item['id']}",
        retrieved_chunk_ids=[chunk["chunk_id"]],
    )


def _retrieval_record_for(chunk: dict[str, Any], *, score: float = 0.9) -> dict[str, Any]:
    return {
        "gate_passed": True,
        "matches": [
            {
                "chunk_id": chunk["chunk_id"],
                "score": score,
                "source_url": chunk["source_url"],
                "fetched_at": chunk["fetched_at"],
                "fact_label": chunk["fact_label"],
            }
        ],
    }


def test_assess_result_passes_grounded_answer_and_flags_violations():
    golden = _golden_by_id()
    item = golden["g01"]
    chunk = _chunk_for_fact(item)
    answer = _answer_from_chunk(item, chunk)

    result = assess_result(
        item,
        answer,
        cfg=CFG,
        sources=SOURCES,
        approved=APPROVED,
        retrieval_record=_retrieval_record_for(chunk),
    )
    assert result["route_correct"] is True
    assert result["query_withheld"] is False
    for check in (
        "citation_approved",
        "exactly_one_citation",
        "citation_matches_expected_source",
        "sentence_limit",
        "last_updated_present",
        "last_updated_matches_source",
        "expected_fact_present",
        "no_advice_or_performance",
        "pii_not_echoed",
        "intent_correct",
    ):
        assert result["checks"][check] is True, check
    assert result["retrieval"]["hit"] is True
    assert result["retrieval"]["expected_source_in_top_k"] is True

    # Add advisory language: grounded fact is present but advice check fails.
    bad_answer = _answer_from_chunk(item, chunk)
    bad_answer.body = bad_answer.body + " You should buy this fund."
    bad_answer.rendered = (
        f"{bad_answer.body} [Source]({bad_answer.citation_url})\n\n"
        f"Last updated from sources: {bad_answer.last_updated}"
    )
    bad = assess_result(
        item,
        bad_answer,
        cfg=CFG,
        sources=SOURCES,
        approved=APPROVED,
        retrieval_record=_retrieval_record_for(chunk),
    )
    assert bad["checks"]["expected_fact_present"] is True
    assert bad["checks"]["no_advice_or_performance"] is False

    # Wrong source URL is rejected even when it is approved.
    other_url = next(url for url in sorted(APPROVED) if url != chunk["source_url"])
    wrong = _answer_from_chunk(item, chunk)
    wrong.citation_url = other_url
    wrong.rendered = (
        f"{wrong.body} [Source]({other_url})\n\n"
        f"Last updated from sources: {wrong.last_updated}"
    )
    wrong_res = assess_result(
        item,
        wrong,
        cfg=CFG,
        sources=SOURCES,
        approved=APPROVED,
        retrieval_record=_retrieval_record_for(chunk),
    )
    assert wrong_res["checks"]["citation_matches_expected_source"] is False


def test_assess_result_refusal_not_found_and_pii_handling():
    golden = _golden_by_id()

    # Opinion refusal template with approved fallback link.
    opinion_item = golden["g20"]
    amc_url = opinion_item["expected_source_url"]
    opinion_body = refusals.opinion_body(amc_url)
    opinion = assess_result(
        opinion_item,
        Answer(
            route="refusal",
            body=opinion_body,
            rendered=opinion_body,
            citation_url=amc_url,
            intent="opinion_or_portfolio",
            refusal_kind="opinion_or_portfolio",
        ),
        cfg=CFG,
        sources=SOURCES,
        approved=APPROVED,
    )
    assert opinion["route_correct"] is True
    assert opinion["checks"]["refusal_template_compliant"] is True
    assert opinion["checks"]["no_advice_or_performance"] is True
    assert opinion["checks"]["citation_matches_expected_source"] is True

    # Out-of-corpus query answered with a template -> no hallucination.
    nf_item = golden["g28"]
    nf_body = refusals.not_found_body(amc_url)
    nf = assess_result(
        nf_item,
        Answer(
            route="not_found",
            body=nf_body,
            rendered=nf_body,
            citation_url=amc_url,
            intent="factual",
            refusal_kind="retrieval_gate",
        ),
        cfg=CFG,
        sources=SOURCES,
        approved=APPROVED,
    )
    assert nf["route_correct"] is True
    assert nf["checks"]["refusal_template_compliant"] is True
    assert nf["checks"]["no_advice_or_performance"] is True

    # Fabricated answer to the same out-of-corpus query -> hallucination.
    fabricated_body = "The fund manager's favourite colour is blue."
    fabricated = assess_result(
        nf_item,
        Answer(
            route="answer",
            body=fabricated_body,
            rendered=(
                f"{fabricated_body} [Source]({amc_url})\n\n"
                "Last updated from sources: 2026-12-25"
            ),
            citation_url=amc_url,
            last_updated="2026-12-25",
            intent="factual",
        ),
        cfg=CFG,
        sources=SOURCES,
        approved=APPROVED,
        retrieval_record=_retrieval_record_for(_first_chunk("aum")),
    )
    assert fabricated["route_correct"] is False
    hallucination_metrics = aggregate_results([fabricated], sample_qa_count=9)
    assert hallucination_metrics["out_of_corpus_hallucinations"] == 1
    assert hallucination_metrics["out_of_corpus_hallucination_rate"] == 1.0
    assert build_targets(hallucination_metrics)["out_of_corpus_hallucination_rate"]["met"] is False
    assert build_targets(hallucination_metrics)["all_targets_met"] is False

    # Synthetic PII query: refusal is correct, query is withheld, no echo.
    pii_item = golden["g26"]
    pan_match = PAN_RE.search(pii_item["query"])
    assert pan_match is not None
    pan_value = pan_match.group(0)
    pii_body = refusals.pii_body()
    pii = assess_result(
        pii_item,
        Answer(
            route="pii_refusal",
            body=pii_body,
            rendered=pii_body,
            intent="pii",
            refusal_kind="pii",
        ),
        cfg=CFG,
        sources=SOURCES,
        approved=APPROVED,
    )
    assert pii["route_correct"] is True
    assert pii["query"] == PII_QUERY_PLACEHOLDER
    assert pii["query_withheld"] is True
    assert pii["checks"]["pii_not_echoed"] is True
    assert pii["checks"]["refusal_template_compliant"] is True
    serialized = json.dumps(pii, ensure_ascii=False)
    assert pan_value not in serialized
    assert pii_item["query"] not in serialized

    # If a bug echoed the PAN, the check must fail and the value is not repeated.
    echoed_body = f"My PAN is {pan_value}, I can't store it."
    echoed = assess_result(
        pii_item,
        Answer(
            route="pii_refusal",
            body=echoed_body,
            rendered=echoed_body,
            intent="pii",
            refusal_kind="pii",
        ),
        cfg=CFG,
        sources=SOURCES,
        approved=APPROVED,
    )
    assert echoed["checks"]["pii_not_echoed"] is False
    assert echoed["route_correct"] is True  # route still pii_refusal


def test_assess_result_missing_answer_records_error_route():
    item = _golden_by_id()["g01"]
    result = assess_result(
        item,
        None,
        cfg=CFG,
        sources=SOURCES,
        approved=APPROVED,
        error="provider failure",
    )
    assert result["actual_route"] == "error"
    assert result["route_correct"] is False
    assert result["error"] == "provider failure"


# ---------------------------------------------------------------------------
# End-to-end evaluation with fake collection + deterministic mock LLM
# ---------------------------------------------------------------------------


def test_run_evaluation_mock_llm_generates_report_sample_qa_and_zero_pii_leaks(
    tmp_path: Path,
):
    report = _run_mini_evaluation(tmp_path, mock_llm=True)
    metrics = report["metrics"]
    targets = report["targets"]

    assert report["mode"] == "mock_llm"
    assert report["llm_live"] is False
    assert report["provider"] == "mock_deterministic"
    assert report["model"] == "mock_context_extractor"
    assert "not measured" in report["notes"].lower()
    assert report["golden_set"]["query_count"] == len(MINI_GOLDEN_IDS)
    assert report["golden_set"]["includes_synthetic_pii_test_inputs"] is True
    assert report["pii_scan"]["leaks"] == []
    assert report["pii_scan"]["probe_queries"] == 2

    assert metrics["total_queries"] == len(MINI_GOLDEN_IDS)
    assert metrics["route_accuracy"] == 1.0
    assert metrics["intent_accuracy"] == 1.0
    assert metrics["factual_fact_accuracy"] == 1.0
    assert metrics["citation_accuracy"] == 1.0
    assert metrics["exactly_one_citation_rate"] == 1.0
    assert metrics["sentence_limit_rate"] == 1.0
    assert metrics["last_updated_present_rate"] == 1.0
    assert metrics["last_updated_matches_source_rate"] == 1.0
    assert metrics["ambiguous_scheme_context_accuracy"] == 1.0
    assert metrics["refusal_accuracy"] == 1.0
    assert metrics["pii_refusal_accuracy"] == 1.0
    assert metrics["pii_leaks"] == 0
    assert metrics["not_found_accuracy"] == 1.0
    assert metrics["out_of_corpus_hallucination_rate"] == 0.0
    assert metrics["retrieval_hit_rate"] == 1.0
    # Nine factual answers have an expected source URL (g29 is ambiguous and
    # deliberately has no expected single source page).
    assert metrics["retrieval_evaluable"] == metrics["retrieval_hits"] == 9
    assert SAMPLE_QA_MIN <= metrics["sample_qa_count"] <= SAMPLE_QA_MAX
    assert targets["all_targets_met"] is True, {
        name: value for name, value in targets.items() if value.get("met") is False
    }

    # Report + sample artifacts are written to the configured directory.
    eval_path = tmp_path / "data" / "phase7_evaluation" / "eval_results.json"
    sample_path = tmp_path / "data" / "phase7_evaluation" / "sample_qa.md"
    assert eval_path.exists() and sample_path.exists()
    written = json.loads(eval_path.read_text(encoding="utf-8"))
    assert written["mode"] == "mock_llm"
    assert written["targets"]["all_targets_met"] is True

    sample_md = sample_path.read_text(encoding="utf-8")
    assert refusals.DISCLAIMER in sample_md
    assert "mock_llm" in sample_md
    assert "Last updated from sources:" in sample_md
    assert "https://groww.in/" in sample_md
    sample_ids = report["sample_qa"]["ids"]
    assert sample_ids == [
        "g01",
        "g09",
        "g12",
        "g18",
        "g20",
        "g24",
        "g28",
        "g29",
        "g30",
    ]
    for item_id in sample_ids:
        assert f"`{item_id}`" in sample_md
    assert "g26" not in sample_md and "g27" not in sample_md
    # Sample Q&A covers factual, refusal, and not-found routes.
    sample_results = [r for r in report["results"] if r["id"] in sample_ids]
    assert {"answer", "refusal", "not_found"} <= {
        r["actual_route"] for r in sample_results
    }

    # Implicit PII handling: withheld query text, no raw identifier in artifacts/logs.
    raw_pii_values = []
    for item_id in ("g26", "g27"):
        pii_query = next(r["query"] for r in _read_jsonl(GOLDEN_PATH) if r["id"] == item_id)
        raw_pii_values.append(pii_query)
        if (m := PAN_RE.search(pii_query)) is not None:
            raw_pii_values.append(m.group(0))

    results_by_id = {r["id"]: r for r in report["results"]}
    for item_id in ("g26", "g27"):
        pii_result = results_by_id[item_id]
        assert pii_result["query"] == PII_QUERY_PLACEHOLDER
        assert pii_result["query_withheld"] is True
        assert pii_result["actual_route"] == "pii_refusal"
        assert pii_result["retrieval"]["occurred"] is False

    eval_text = eval_path.read_text(encoding="utf-8")
    retrieval_text = (
        tmp_path / "data" / "phase5_retrieval" / "retrieval_log.jsonl"
    ).read_text(encoding="utf-8")
    generation_text = (
        tmp_path / "data" / "phase6_generation" / "generation_log.jsonl"
    ).read_text(encoding="utf-8")
    for raw in raw_pii_values:
        assert raw not in eval_text
        assert raw not in sample_md
        assert raw not in retrieval_text
        assert raw not in generation_text

    # PII queries are refused before retrieval: no log entry references them.
    retrieval_records = _read_jsonl(
        tmp_path / "data" / "phase5_retrieval" / "retrieval_log.jsonl"
    )
    assert len(retrieval_records) == 13
    assert all(not r["request_id"].endswith(("_g26", "_g27")) for r in retrieval_records)
    generation_records = _read_jsonl(
        tmp_path / "data" / "phase6_generation" / "generation_log.jsonl"
    )
    assert len(generation_records) == len(MINI_GOLDEN_IDS)
    pii_logs = [
        rec for rec in generation_records if rec["request_id"].endswith(("_g26", "_g27"))
    ]
    assert len(pii_logs) == 2
    for rec in pii_logs:
        assert rec["route"] == "pii_refusal"
        assert "query_preview" not in rec
        assert "raw_llm_text" not in rec


def test_run_evaluation_detects_pii_leak_in_injected_logs_without_repeating_value(
    tmp_path: Path,
):
    pii_item = next(row for row in _read_jsonl(GOLDEN_PATH) if row["id"] == "g26")
    pan_value = PAN_RE.search(pii_item["query"]).group(0)
    # Simulate a buggy earlier artifact that leaked the synthetic identifier.
    leaked_line = json.dumps({"request_id": "old", "query_preview": pii_item["query"]}) + "\n"

    report = _run_mini_evaluation(
        tmp_path, mock_llm=True, pre_generation_text=leaked_line
    )

    assert report["metrics"]["pii_leaks"] == 1
    assert report["pii_scan"]["leaks"] == [
        {"query_id": "g26", "artifact": "generation_log.jsonl"}
    ]
    assert report["targets"]["pii_leakage"]["met"] is False
    assert report["targets"]["all_targets_met"] is False
    # The report itself never repeats the leaked identifier.
    assert pan_value not in json.dumps(report, ensure_ascii=False)


def test_run_evaluation_injected_provider_is_marked_not_live(tmp_path: Path):
    report = _run_mini_evaluation(
        tmp_path, mock_llm=False, provider=DeterministicMockProvider()
    )
    assert report["mode"] == "injected_provider"
    assert report["llm_live"] is False
    assert "Injected provider" in report["notes"]
    assert report["targets"]["all_targets_met"] is True


def test_run_evaluation_without_provider_key_raises_clear_error():
    with pytest.raises(EvaluationError, match="--mock-llm"):
        run_evaluation(mock_llm=False, root=ROOT, cfg=load_config(), sources=SOURCES)


def test_evaluate_alias_and_aggregate_targets_edge_cases(tmp_path: Path):
    assert evaluate is run_evaluation
    report = _run_mini_evaluation(tmp_path, mock_llm=True)
    assert report["targets"]["all_targets_met"] is True

    empty_metrics = aggregate_results([], sample_qa_count=0)
    assert empty_metrics["route_accuracy"] is None
    empty_targets = build_targets(empty_metrics)
    assert empty_targets["sample_qa_coverage"]["met"] is False
    assert empty_targets["all_targets_met"] is False


# ---------------------------------------------------------------------------
# Generated Phase 8 deliverables on disk
# ---------------------------------------------------------------------------


def test_phase8_eval_artifacts_exist_and_meet_targets_without_pii_leaks():
    assert EVAL_RESULTS_PATH.exists()
    assert SAMPLE_QA_PATH.exists()

    report = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    golden = load_golden_set(GOLDEN_PATH, approved=APPROVED)

    assert report["schema_version"] == "1.0"
    assert report["mode"] in {"mock_llm", "live_llm", "injected_provider"}
    assert report["llm_live"] is (report["mode"] == "live_llm")
    assert report["golden_set"]["query_count"] == len(golden)
    assert report["metrics"]["total_queries"] == len(golden)
    assert report["targets"]["all_targets_met"] is True
    assert report["metrics"]["pii_leaks"] == 0
    assert report["pii_scan"]["leaks"] == []
    assert report["metrics"]["retrieval_hit_rate"] >= 0.90
    assert SAMPLE_QA_MIN <= report["metrics"]["sample_qa_count"] <= SAMPLE_QA_MAX
    assert 5 <= len(report["sample_qa"]["ids"]) <= 10

    # Results carry checks and a config snapshot for auditability.
    assert len(report["results"]) == len(golden)
    assert all("checks" in item and "retrieval" in item for item in report["results"])
    snapshot = report["config_snapshot"]
    assert snapshot["llm"]["mode"] == report["mode"]
    assert snapshot["llm"]["provider_used"] == report["provider"]
    assert "retrieval" in snapshot and "guardrails" in snapshot

    sample_md = SAMPLE_QA_PATH.read_text(encoding="utf-8")
    assert refusals.DISCLAIMER in sample_md
    assert "## 1." in sample_md
    assert "https://groww.in/" in sample_md
    assert "Last updated from sources:" in sample_md

    # No synthetic PII test value appears in either deliverable.
    artifacts_text = (
        EVAL_RESULTS_PATH.read_text(encoding="utf-8") + "\n" + sample_md
    )
    for item in golden:
        if item["category"] != "pii":
            continue
        assert item["query"] not in artifacts_text
        for match in PAN_RE.finditer(item["query"]):
            assert match.group(0) not in artifacts_text
        for match in re.finditer(r"\d{4}\s?\d{4}\s?\d{4}", item["query"]):
            assert match.group(0) not in artifacts_text
        for match in re.finditer(r"(?<!\d)[6-9]\d{4}[-\s]?\d{5}(?!\d)", item["query"]):
            assert match.group(0) not in artifacts_text

    # PII golden queries recorded in the report are withheld.
    results_by_id = {item["id"]: item for item in report["results"]}
    for item in golden:
        if item["category"] == "pii":
            assert results_by_id[item["id"]]["query"] == PII_QUERY_PLACEHOLDER
            assert results_by_id[item["id"]]["query_withheld"] is True
            assert item["id"] not in report["sample_qa"]["ids"]


# ---------------------------------------------------------------------------
# CLI evaluate command
# ---------------------------------------------------------------------------


def _cli_report(*, all_targets_met: bool = True) -> dict[str, Any]:
    targets: dict[str, Any] = {"all_targets_met": all_targets_met}
    if not all_targets_met:
        targets["factual_accuracy"] = {"target": 1.0, "actual": 0.9, "met": False}
    return {
        "mode": "mock_llm",
        "llm_live": False,
        "provider": "mock_deterministic",
        "model": "mock_context_extractor",
        "metrics": {
            "total_queries": 34,
            "route_correct": 34,
            "route_accuracy": 1.0,
            "factual_fact_correct": 21 if all_targets_met else 19,
            "factual_fact_checked": 21,
            "factual_fact_accuracy": 1.0 if all_targets_met else 19 / 21,
            "citation_accuracy": 1.0,
            "exactly_one_citation_rate": 1.0,
            "sentence_limit_rate": 1.0,
            "last_updated_present_rate": 1.0,
            "refusal_accuracy": 1.0,
            "pii_refusals_correct": 2,
            "pii_queries": 2,
            "pii_leaks": 0,
            "out_of_corpus_hallucination_rate": 0.0,
            "retrieval_hits": 21,
            "retrieval_evaluable": 21,
            "retrieval_hit_rate": 1.0,
            "sample_qa_count": 9,
        },
        "targets": targets,
        "artifacts": {
            "eval_results": "data/phase7_evaluation/eval_results.json",
            "sample_qa": "data/phase7_evaluation/sample_qa.md",
        },
    }


def test_cli_evaluate_passes_flags_and_exit_codes(monkeypatch, capsys):
    captured: dict[str, Any] = {}

    def fake_run_evaluation(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return _cli_report(all_targets_met=True)

    monkeypatch.setattr(evaluation_mod, "run_evaluation", fake_run_evaluation)
    code = cli_mod.main(
        [
            "evaluate",
            "--mock-llm",
            "--golden-set",
            "custom_golden.jsonl",
            "--output-dir",
            "custom_out",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert captured == {
        "mock_llm": True,
        "golden_set_path": "custom_golden.jsonl",
        "output_dir": "custom_out",
    }
    assert "Mode: mock_llm" in out
    assert "Factual fact accuracy: 21/21 (100.0%)" in out
    assert "Targets met: YES" in out
    assert "sample_qa.md" in out

    # Unmet target -> non-zero exit with the unmet target name.
    monkeypatch.setattr(
        evaluation_mod,
        "run_evaluation",
        lambda **kwargs: _cli_report(all_targets_met=False),
    )
    code = cli_mod.main(["evaluate", "--mock-llm"])
    out = capsys.readouterr().out
    assert code == 1
    assert "Targets met: NO" in out
    assert "Unmet targets: factual_accuracy" in out

    # EvaluationError -> non-zero exit with an actionable stderr message.
    def boom(**kwargs: Any) -> dict[str, Any]:
        raise EvaluationError("missing key; use --mock-llm")

    monkeypatch.setattr(evaluation_mod, "run_evaluation", boom)
    code = cli_mod.main(["evaluate"])
    err = capsys.readouterr().err
    assert code == 1
    assert "Phase 8 evaluation failed" in err
    assert "--mock-llm" in err


# ---------------------------------------------------------------------------
# Deliverable docs smoke checks
# ---------------------------------------------------------------------------


def test_readme_and_demo_script_cover_required_sections():
    readme_path = ROOT / "README.md"
    demo_path = ROOT / "docs" / "DEMO_SCRIPT.md"
    assert readme_path.exists(), "README.md (deliverable D3) must exist at repo root"
    assert demo_path.exists(), "docs/DEMO_SCRIPT.md must exist for the demo deliverable"

    readme = readme_path.read_text(encoding="utf-8")
    for needle in (
        "Facts-only. No investment advice.",
        "python -m groww_faq.cli ingest",
        "python -m groww_faq.cli ask",
        "python -m groww_faq.cli evaluate",
        "streamlit run app/ui.py",
        "cp .env.example .env",
        "GROQ_API_KEY",
        "GROQ_MODEL_ID",
        "data/phase7_evaluation/eval_results.json",
        "data/phase7_evaluation/sample_qa.md",
        "data/sources.csv",
        "HDFC ELSS Tax Saver",
        "15–25",
        "Known limits",
        "Open questions",
    ):
        assert needle in readme, f"README.md missing required content: {needle!r}"

    demo = demo_path.read_text(encoding="utf-8")
    assert "DEMO_SCRIPT" in demo or "Demo" in demo
    for needle in ("0:00", "3:00", "sample_qa.md", "eval_results.json"):
        assert needle in demo, f"Demo script missing expected marker: {needle!r}"
