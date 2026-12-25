"""Tests for Phase 6 — Guardrails and LLM Generation."""

from __future__ import annotations

import builtins
import copy
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from groww_faq.config import ROOT, load_config, load_sources
from groww_faq.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from groww_faq.generation.service import answer_question
from groww_faq.guardrails import intent as intent_mod
from groww_faq.guardrails import pii as pii_mod
from groww_faq.guardrails import refusals as refusals_mod
from groww_faq.guardrails.validators import (
    count_sentences,
    has_advice_or_performance_claim,
    parse_json,
    sanitize_generated_answer,
    validate_answer,
)
from groww_faq.llm.anthropic_provider import AnthropicProvider
from groww_faq.llm.base import LLMProviderError, LLMResult
from groww_faq.llm.factory import create_provider
from groww_faq.llm.gemini_provider import GeminiProvider
from groww_faq.llm.groq_provider import GroqProvider
from groww_faq.llm.mistral_provider import MistralProvider
from groww_faq.llm.openai_provider import OpenAIProvider

LARGE_SCHEME = "HDFC Large Cap Fund Direct Growth"
FLEXI_SCHEME = "HDFC Flexi Cap Direct Plan Growth"
ELSS_SCHEME = "HDFC ELSS Tax Saver Fund Direct Plan Growth"
MID_SCHEME = "HDFC Mid Cap Fund Direct Growth"
AMC_SCHEME = "HDFC Mutual Fund — AMC Overview"

SOURCES = load_sources(load_config())
SOURCE_BY_NAME = {src.display_name(): src for src in SOURCES}
AMC_URL = SOURCE_BY_NAME[AMC_SCHEME].url
LARGE_URL = SOURCE_BY_NAME[LARGE_SCHEME].url
MID_URL = SOURCE_BY_NAME[MID_SCHEME].url
FLEXI_URL = SOURCE_BY_NAME[FLEXI_SCHEME].url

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


@pytest.fixture(autouse=True)
def _clear_llm_env(monkeypatch):
    for name in ALL_LLM_ENV:
        monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------------------
# Helpers: temporary config / retrieval fakes / fake LLM provider
# ---------------------------------------------------------------------------


def _make_cfg(base: Path) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config())
    for key, rel in (
        ("data_dir", "data"),
        ("phase1_dir", "data/phase1_loading"),
        ("phase2_dir", "data/phase2_chunking"),
        ("phase3_dir", "data/phase3_embeddings"),
        ("phase4_dir", "data/phase4_vectorstore"),
        ("phase5_dir", "data/phase5_retrieval"),
        ("phase6_dir", "data/phase6_generation"),
    ):
        cfg["paths"][key] = str(base / rel)
    cfg["vector_store"]["persist_directory"] = str(base / "data/phase4_vectorstore/chroma")
    return cfg


def _write_embedding_manifest(base: Path, cfg: dict[str, Any]) -> None:
    phase3 = base / "data/phase3_embeddings"
    phase3.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "ok",
        "embedding_model": cfg["embedding"]["model_name"],
        "dimension": 4,
        "chunk_count": 97,
    }
    (phase3 / "embedding_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


class FakeEmbedder:
    def __init__(self, model_name: str | None = None, dim: int = 4):
        self.model_name = model_name
        self.dim = dim
        self.encoded: list[list[str]] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.encoded.append(list(texts))
        return np.ones((len(texts), self.dim), dtype=np.float32)


class FakeCollection:
    name = "groww_mf_faq"

    def __init__(
        self,
        responses: dict[str | None, list[tuple[str, str, dict[str, Any], float]]] | None = None,
    ):
        self.responses = responses or {}
        self.configuration = {"hnsw": {"space": "cosine"}}
        self.calls: list[dict[str, Any]] = []

    def count(self) -> int:
        return 97

    def query(self, **kwargs: Any) -> dict[str, Any]:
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


def _item(
    chunk_id: str,
    scheme: str,
    fact_label: str,
    score: float,
    *,
    text: str | None = None,
    section: str = "Facts",
    fetched_at: str = "2026-12-25T07:52:04Z",
    source_url: str | None = None,
) -> tuple[str, str, dict[str, Any], float]:
    src = SOURCE_BY_NAME[scheme]
    metadata = {
        "source_id": src.source_id,
        "source_url": source_url or src.url,
        "page_type": src.page_type,
        "scheme_name": scheme,
        "section": section,
        "fact_label": fact_label,
        "fetched_at": fetched_at,
        "content_sha256": f"sha-{chunk_id}",
    }
    document = text or f"{scheme} — {fact_label}: sample value ({chunk_id})."
    return (chunk_id, document, metadata, score)


class FakeProvider:
    def __init__(
        self,
        outputs: list[Any] | None = None,
        *,
        provider: str = "fake",
        model: str = "fake-model",
    ):
        self.outputs = deque(outputs or [])
        self.provider = provider
        self.model = model
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> LLMResult:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
        )
        if not self.outputs:
            raise RuntimeError("FakeProvider has no queued output")
        item = self.outputs.popleft()
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, LLMResult):
            return item
        return LLMResult(
            text=str(item),
            provider=self.provider,
            model=self.model,
            latency_ms=3,
            usage={"total_tokens": 12},
        )


def _large_cap_collection(passing: bool = True) -> FakeCollection:
    score = 0.92 if passing else 0.10
    items = [
        _item(
            "expense-large",
            LARGE_SCHEME,
            "expense_ratio",
            score,
            text="HDFC Large Cap Fund Direct Growth — Expense ratio: 1.00%.",
            section="Fund details",
        ),
        _item(
            "category-large",
            LARGE_SCHEME,
            "category",
            score - 0.05,
            text="HDFC Large Cap Fund Direct Growth — Category: Large Cap.",
            section="Scheme profile",
        ),
    ]
    return FakeCollection({LARGE_SCHEME: items})


def _valid_payload(
    *,
    answer: str = "HDFC Large Cap Fund Direct Growth has an expense ratio of 1.00%.",
    citation_url: str = LARGE_URL,
    route: str = "answer",
) -> str:
    return json.dumps(
        {
            "route": route,
            "answer": answer,
            "citation_url": citation_url,
            "last_updated": "1999-01-01",
        }
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _generation_log(base: Path) -> list[dict[str, Any]]:
    return _read_jsonl(base / "data/phase6_generation/generation_log.jsonl")


def _retrieval_log(base: Path) -> list[dict[str, Any]]:
    return _read_jsonl(base / "data/phase5_retrieval/retrieval_log.jsonl")


# ---------------------------------------------------------------------------
# PII filter
# ---------------------------------------------------------------------------


def test_pii_detects_pan_aadhaar_otp_email_phone_and_account_context():
    assert pii_mod.detect_pii("My PAN is ABCDE1234F, check my account") == ["pan"]
    assert pii_mod.detect_pii("pan: abcde1234f") == ["pan"]
    assert pii_mod.detect_pii("My Aadhaar is 1234 5678 9012") == ["aadhaar"]
    assert pii_mod.detect_pii("Aadhaar 123456789012") == ["aadhaar"]
    assert pii_mod.detect_pii("My OTP is 123456") == ["otp"]
    assert pii_mod.detect_pii("Use the one-time password 654321") == ["otp"]
    assert pii_mod.detect_pii("Write to me at user.name+tag@example.co.in") == ["email"]
    assert pii_mod.detect_pii("Call me on 9876543210") == ["phone"]
    assert pii_mod.detect_pii("Call +91 98765 43210") == ["phone"]
    assert pii_mod.detect_pii("My account number is 1234567890") == ["account_number"]
    assert pii_mod.detect_pii("a/c no 4455667788") == ["account_number"]
    # Explicit keyword + identifier-shaped value is treated as a PII attempt.
    assert "pan" in pii_mod.detect_pii("my pan number is 123456")
    assert pii_mod.detect_pii("My Aadhaar is 1234 5678 9012 and phone 9876543210") == [
        "aadhaar",
        "phone",
    ]
    check = pii_mod.check_pii("My PAN is ABCDE1234F")
    assert check.detected is True
    assert check.has_pii is True
    assert bool(check) is True
    assert check.pii_types == ["pan"]


def test_pii_does_not_flag_factual_queries_or_longer_digit_runs():
    factual = [
        "What is the expense ratio of HDFC Large Cap Fund Direct Growth?",
        "What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?",
        "What is the lock-in period for HDFC ELSS Tax Saver Fund?",
        "How to download capital-gains statement?",
        "What is the riskometer level of HDFC Flexi Cap Direct Plan Growth?",
        "What is the benchmark of HDFC Large Cap Fund Direct Growth?",
        "What is the AUM of HDFC Mutual Fund?",
        "What is the exit load after 1 year?",
    ]
    for query in factual:
        assert pii_mod.detect_pii(query) == [], query
        assert pii_mod.check_pii(query).detected is False

    # A 15-digit sequence must not be partially matched as phone/Aadhaar.
    assert "phone" not in pii_mod.detect_pii("Reference 123456789012345")
    assert "aadhaar" not in pii_mod.detect_pii("Reference 123456789012345")


def test_pii_redaction_masks_values_and_never_returns_originals():
    cases = {
        "My PAN is ABCDE1234F, check my account": "ABCDE1234F",
        "My Aadhaar is 1234 5678 9012 and phone 9876543210": "1234 5678 9012",
        "Email me at user@example.com": "user@example.com",
        "My OTP is 123456": "123456",
        "My account number is 1234567890": "1234567890",
    }
    for text, secret in cases.items():
        redacted = pii_mod.redact_pii(text)
        assert secret not in redacted
        assert "[REDACTED_" in redacted


# ---------------------------------------------------------------------------
# Intent router
# ---------------------------------------------------------------------------


def test_intent_factual_questions_route_to_factual():
    queries = [
        "What is the expense ratio of HDFC Large Cap Fund Direct Growth?",
        "What is the lock-in period for HDFC ELSS Tax Saver Fund Direct Plan Growth?",
        "What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?",
        "What is the exit load of HDFC Mid Cap Fund Direct Growth?",
        "What is the riskometer level of HDFC Flexi Cap Direct Plan Growth?",
        "What is the benchmark of HDFC Large Cap Fund Direct Growth?",
        "How to download capital-gains statement?",
        "How can I download my mutual fund statement?",
        "What is the tax implication of HDFC Flexi Cap Direct Plan Growth?",
        "What is the AUM of HDFC Mutual Fund?",
        "What is the minimum investment for HDFC ELSS Tax Saver Fund?",
    ]
    for query in queries:
        assert intent_mod.classify(query, SOURCES) == "factual", query


def test_intent_router_refuses_performance_and_opinion_queries():
    performance = [
        "Which HDFC fund gave better returns last year?",
        "What is the 5-year return of HDFC Mid Cap Fund?",
        "What is the CAGR of HDFC Large Cap Fund?",
        "Compare performance of HDFC Mid Cap and Flexi Cap",
        "What will be the absolute return over 3 years?",
        "How much will my 10000 grow in 5 years?",
    ]
    for query in performance:
        assert intent_mod.classify(query, SOURCES) == "performance", query

    opinion = [
        "Should I buy HDFC Flexi Cap Direct Plan Growth?",
        "Is HDFC Mid Cap Fund good for me?",
        "Which HDFC fund should I add to my portfolio?",
        "Should I sell my ELSS to buy Large Cap?",
        "Recommend a fund for my investment",
        "Which HDFC fund is best?",
        "Is it safe to invest in HDFC Mid Cap Fund?",
        "What is the best fund for my portfolio?",
    ]
    for query in opinion:
        assert intent_mod.classify(query, SOURCES) == "opinion_or_portfolio", query


def test_intent_router_priority_pii_then_performance_then_opinion_then_scope():
    # PII wins over every other signal.
    assert intent_mod.classify("Should I buy this fund? My PAN is ABCDE1234F", SOURCES) == "pii"
    # Performance check runs before opinion.
    assert (
        intent_mod.classify("Should I buy the fund that gave better returns?", SOURCES)
        == "performance"
    )
    assert intent_mod.classify("Tell me a joke", SOURCES) == "out_of_scope"
    assert intent_mod.classify("What is the weather in Mumbai?", SOURCES) == "out_of_scope"
    assert intent_mod.classify("", SOURCES) == "out_of_scope"
    # Bare fact-keyword queries remain factual (Phase 5/LLM handles ambiguity).
    assert intent_mod.classify("What is the expense ratio?", SOURCES) == "factual"


# ---------------------------------------------------------------------------
# Refusal templates and official link fallbacks
# ---------------------------------------------------------------------------


def test_refusal_templates_use_official_links_and_fallbacks():
    cfg = copy.deepcopy(load_config())
    cfg["guardrails"] = {"education_url": "", "factsheet_url_template": ""}

    assert refusals_mod.education_link(cfg, SOURCES) == AMC_URL
    assert refusals_mod.amc_overview_url(SOURCES) == AMC_URL
    assert refusals_mod.factsheet_link(cfg, SOURCES, "What is the 5-year return of HDFC Mid Cap Fund?") == MID_URL
    assert refusals_mod.factsheet_link(cfg, SOURCES, "Compare returns of HDFC Mid Cap and HDFC Large Cap") == AMC_URL

    cfg["guardrails"] = {
        "education_url": "https://groww.in/mutual-funds",
        "factsheet_url_template": "https://groww.in/mutual-funds/{source_id}/factsheet",
    }
    assert refusals_mod.education_link(cfg, SOURCES) == "https://groww.in/mutual-funds"
    assert (
        refusals_mod.factsheet_link(cfg, SOURCES, "5-year return of HDFC Mid Cap Fund?")
        == f"https://groww.in/mutual-funds/{SOURCE_BY_NAME[MID_SCHEME].source_id}/factsheet"
    )

    # Non-official configured URLs are rejected and fall back to groww.in.
    cfg["guardrails"] = {
        "education_url": "https://example.com/blog",
        "factsheet_url_template": "https://example.com/{source_id}",
    }
    assert refusals_mod.education_link(cfg, SOURCES) == AMC_URL
    assert (
        refusals_mod.factsheet_link(cfg, SOURCES, "5-year return of HDFC Mid Cap Fund?")
        == MID_URL
    )

    for body in (
        refusals_mod.opinion_body(AMC_URL),
        refusals_mod.performance_body(MID_URL),
        refusals_mod.not_found_body(LARGE_URL),
        refusals_mod.out_of_scope_body(),
        refusals_mod.temporary_unavailable_body(AMC_URL),
    ):
        assert "Facts-only. No investment advice." in body
    assert AMC_URL in refusals_mod.opinion_body(AMC_URL)
    assert MID_URL in refusals_mod.performance_body(MID_URL)
    assert LARGE_URL in refusals_mod.not_found_body(LARGE_URL)
    assert "https://groww.in/" in refusals_mod.not_found_body("https://evil.example/x")

    pii_body = refusals_mod.pii_body()
    assert "PAN" in pii_body and "Aadhaar" in pii_body and "OTP" in pii_body
    assert "can't accept or store" in pii_body
    assert "http" not in pii_body


def test_best_match_url_only_uses_approved_sources():
    matches = [
        {"chunk_id": "x", "source_url": "https://evil.example/page"},
        {"chunk_id": "y", "source_url": FLEXI_URL},
        {"chunk_id": "z", "source_url": LARGE_URL},
    ]
    assert refusals_mod.best_match_url(matches, SOURCES) == FLEXI_URL
    assert refusals_mod.best_match_url([], SOURCES) == AMC_URL
    assert refusals_mod.best_match_url(matches[:1], SOURCES) == AMC_URL


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------


def _context(url: str = LARGE_URL, chunk_id: str = "expense-large") -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": chunk_id,
            "source_url": url,
            "text": "HDFC Large Cap Fund Direct Growth — Expense ratio: 1.00%.",
            "scheme_name": LARGE_SCHEME,
            "section": "Fund details",
            "fact_label": "expense_ratio",
            "fetched_at": "2026-12-25T07:52:04Z",
        }
    ]


def test_parse_json_tolerates_code_fences_and_surrounding_text():
    assert parse_json('{"route": "answer"}') == {"route": "answer"}
    assert parse_json('```json\n{"route": "answer"}\n```') == {"route": "answer"}
    assert parse_json('Here is the JSON:\n```\n{"route": "not_found"}\n```') == {
        "route": "not_found"
    }
    for bad in ("", "not json", "[1, 2]", "{bad json}", None):
        with pytest.raises(ValueError):
            parse_json(bad)  # type: ignore[arg-type]


def test_sanitize_generated_answer_strips_urls_and_last_updated_lines():
    cleaned, had_urls = sanitize_generated_answer(
        "Expense ratio is 1.00%. See https://evil.example/x\n"
        "Last updated from sources: 1999-01-01"
    )
    assert had_urls is True
    assert "http" not in cleaned
    assert "Last updated" not in cleaned
    assert cleaned.startswith("Expense ratio is 1.00%.")

    link_cleaned, had_links = sanitize_generated_answer(
        "Expense ratio is 1.00%. [extra](https://evil.example/y)"
    )
    assert had_links is True
    assert "http" not in link_cleaned and "evil" not in link_cleaned


def test_count_sentences_handles_decimals_abbreviations_and_links():
    assert count_sentences("") == 0
    assert count_sentences("One sentence") == 1
    assert count_sentences("First. Second! Third?") == 3
    assert count_sentences("The expense ratio is 0.74%. It is low.") == 2
    assert count_sentences("Minimum SIP is Rs. 500 per month.") == 1
    assert count_sentences("See https://groww.in/x. Next.") == 1
    assert count_sentences("A [Source](https://groww.in/x)") == 1


def test_has_advice_or_performance_claim_keeps_factual_terms_safe():
    banned = [
        "You should buy this fund.",
        "We recommend this scheme.",
        "I recommend holding.",
        "This fund gives guaranteed returns.",
        "It offers assured returns.",
        "It has better returns than peers.",
        "The fund will outperform the benchmark.",
        "You can sell now.",
        "Returns are expected to grow.",
    ]
    for text in banned:
        assert has_advice_or_performance_claim(text) is True, text

    safe_factual = [
        "The exit load is Nil.",
        "The lock-in period is 3 years.",
        "If you redeem within one year, returns are taxed at 20%.",
        "The benchmark is NIFTY 100 Total Return Index.",
        "The riskometer level is Very High Risk.",
    ]
    for text in safe_factual:
        assert has_advice_or_performance_claim(text) is False, text


def test_validate_answer_accepts_grounded_answer_and_derives_last_updated():
    parsed = {
        "route": "answer",
        "answer": "HDFC Large Cap Fund Direct Growth has an expense ratio of 1.00%.",
        "citation_url": LARGE_URL,
        "last_updated": "1999-01-01",
    }
    result = validate_answer(parsed, _context(), {LARGE_URL, MID_URL})
    assert result.valid is True
    assert result.passed is True
    assert all(result.checks.values()), result.checks
    assert result.citation_url == LARGE_URL
    assert result.citation_chunk_id == "expense-large"
    assert result.last_updated == "2026-12-25"  # derived from chunk fetched_at, not LLM
    assert result.sanitized_answer == parsed["answer"]
    assert result.sentence_count == 1
    assert result.errors == []


def test_validate_answer_rejects_bad_route_citation_length_advice_and_pii():
    good = {
        "route": "answer",
        "answer": "HDFC Large Cap Fund Direct Growth has an expense ratio of 1.00%.",
        "citation_url": LARGE_URL,
    }
    approved = {LARGE_URL, MID_URL}

    # Invalid or missing route.
    assert validate_answer({**good, "route": "factual"}, _context(), approved).valid is False
    assert validate_answer({**good, "route": None}, _context(), approved).valid is False

    # Empty answer.
    assert validate_answer({**good, "answer": "  "}, _context(), approved).valid is False

    # Citation not in context or not approved.
    no_ctx = validate_answer({**good, "citation_url": MID_URL}, _context(), approved)
    assert no_ctx.valid is False and no_ctx.checks["citation_in_context"] is False
    not_approved = validate_answer(good, _context(), {MID_URL})
    assert not_approved.valid is False and not_approved.checks["citation_approved"] is False
    missing_citation = validate_answer({**good, "citation_url": ""}, _context(), approved)
    assert missing_citation.valid is False

    # More than 3 sentences.
    too_long = {**good, "answer": "One. Two. Three. Four."}
    length = validate_answer(too_long, _context(), approved, max_sentences=3)
    assert length.valid is False
    assert length.checks["sentence_limit"] is False
    assert length.sentence_count == 4

    # Advisory/performance claim.
    advice = validate_answer(
        {**good, "answer": "You should buy this scheme for guaranteed returns."},
        _context(),
        approved,
    )
    assert advice.valid is False
    assert advice.checks["no_advice_or_performance"] is False

    # PII echoed in generated output.
    pii = validate_answer(
        {**good, "answer": "Share your PAN ABCDE1234F to proceed."},
        _context(),
        approved,
    )
    assert pii.valid is False
    assert pii.checks["no_pii"] is False


def test_validate_answer_strips_extra_urls_and_accepts_safe_template_routes():
    parsed = {
        "route": "answer",
        "answer": "The expense ratio is 1.00%. See https://evil.example/x for more.",
        "citation_url": LARGE_URL,
    }
    result = validate_answer(parsed, _context(), {LARGE_URL})
    assert result.valid is True
    assert "http" not in result.sanitized_answer
    assert result.urls_stripped is True

    for route in ("not_found", "refusal"):
        res = validate_answer({"route": route, "answer": ""}, _context(), {LARGE_URL})
        assert res.valid is True
        assert res.citation_url == ""
        assert res.last_updated == ""


def test_build_user_prompt_contains_question_context_and_optional_feedback():
    chunks = [
        {
            "text": "HDFC Large Cap Fund Direct Growth — Expense ratio: 1.00%.",
            "source_url": LARGE_URL,
            "scheme_name": LARGE_SCHEME,
            "section": "Fund details",
            "fact_label": "expense_ratio",
            "fetched_at": "2026-12-25T07:52:04Z",
        }
    ]
    prompt = build_user_prompt("What is the expense ratio?", chunks)
    assert prompt.startswith("QUESTION:\nWhat is the expense ratio?\n\nCONTEXT:\n[1]")
    assert "text: HDFC Large Cap Fund Direct Growth — Expense ratio: 1.00%." in prompt
    assert f"source_url: {LARGE_URL}" in prompt
    assert "fact_label: expense_ratio" in prompt
    assert "fetched_at: 2026-12-25T07:52:04Z" in prompt
    assert "VALIDATION FEEDBACK" not in prompt

    repaired = build_user_prompt(
        "What is the expense ratio?", chunks, feedback=["answer is too long"]
    )
    assert "VALIDATION FEEDBACK" in repaired
    assert "- answer is too long" in repaired
    assert "Return ONLY valid JSON" in repaired


# ---------------------------------------------------------------------------
# LLM provider adapters and factory
# ---------------------------------------------------------------------------


def _groq_response(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 9}),
    )


def test_groq_provider_uses_json_mode_and_retries_without_it_when_rejected():
    class FakeCompletions:
        def __init__(self):
            self.calls: list[dict[str, Any]] = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            if "response_format" in kwargs:
                raise RuntimeError("response_format json_object is not supported")
            return _groq_response('{"route": "answer"}')

    completions = FakeCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    provider = GroqProvider("qwen/test", "gsk-secret", client=client)
    result = provider.generate(
        "system", "user", temperature=0.0, max_output_tokens=220
    )
    assert result.text == '{"route": "answer"}'
    assert result.provider == "groq"
    assert result.model == "qwen/test"
    assert result.usage == {"total_tokens": 9}
    assert isinstance(result.latency_ms, int)
    assert len(completions.calls) == 2
    assert completions.calls[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in completions.calls[1]
    assert completions.calls[0]["max_tokens"] == 220
    assert completions.calls[0]["temperature"] == 0.0


def test_openai_anthropic_mistral_and_gemini_adapters_with_injected_clients():
    # OpenAI
    openai_calls: list[dict[str, Any]] = []

    def openai_create(**kwargs):
        openai_calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": 1}'))],
            usage={"total_tokens": 5},
        )

    openai_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=openai_create))
    )
    oa = OpenAIProvider("gpt-test", "key", client=openai_client)
    res = oa.generate("sys", "usr", temperature=0.0, max_output_tokens=100)
    assert res.text == '{"ok": 1}' and res.provider == "openai" and res.model == "gpt-test"
    assert res.usage == {"total_tokens": 5}
    assert openai_calls[0]["messages"][0] == {"role": "system", "content": "sys"}
    assert openai_calls[0]["response_format"] == {"type": "json_object"}

    # Anthropic
    anthropic_calls: list[dict[str, Any]] = []

    def anthropic_create(**kwargs):
        anthropic_calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(text='{"ok": '), SimpleNamespace(text="1}")],
            usage={"input_tokens": 3},
        )

    anthropic_client = SimpleNamespace(
        messages=SimpleNamespace(create=anthropic_create)
    )
    an = AnthropicProvider("claude-test", "key", client=anthropic_client)
    res = an.generate("sys", "usr", temperature=0.0, max_output_tokens=80)
    assert res.text == '{"ok": 1}' and res.provider == "anthropic"
    assert anthropic_calls[0]["system"] == "sys"
    assert anthropic_calls[0]["messages"] == [{"role": "user", "content": "usr"}]

    # Mistral
    mistral_calls: list[dict[str, Any]] = []

    def mistral_complete(**kwargs):
        mistral_calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": 1}'))],
            usage={"total_tokens": 4},
        )

    mistral_client = SimpleNamespace(
        chat=SimpleNamespace(complete=mistral_complete)
    )
    mi = MistralProvider("mistral-test", "key", client=mistral_client)
    res = mi.generate("sys", "usr", temperature=0.0, max_output_tokens=60)
    assert res.text == '{"ok": 1}' and res.provider == "mistral"
    assert mistral_calls[0]["response_format"] == {"type": "json_object"}

    # Gemini (injected client path)
    gemini_calls: list[dict[str, Any]] = []

    def gemini_generate(user_prompt, **kwargs):
        gemini_calls.append({"user_prompt": user_prompt, **kwargs})
        return SimpleNamespace(text='{"ok": 1}', usage_metadata={"total_token_count": 6})

    gemini_client = SimpleNamespace(generate_content=gemini_generate)
    ge = GeminiProvider("gemini-test", "key", client=gemini_client)
    res = ge.generate("sys", "usr", temperature=0.0, max_output_tokens=90)
    assert res.text == '{"ok": 1}' and res.provider == "gemini"
    assert res.usage == {"total_token_count": 6}
    assert gemini_calls[0]["system_instruction"] == "sys"
    assert gemini_calls[0]["generation_config"]["max_output_tokens"] == 90


def test_factory_selects_provider_from_config_and_env(monkeypatch):
    cfg = load_config()
    monkeypatch.setenv("GROQ_MODEL_ID", "qwen/qwen3.8-27b")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")
    provider = create_provider(cfg)
    assert isinstance(provider, GroqProvider)
    assert provider.model == "qwen/qwen3.8-27b"

    # LLM_PROVIDER env override selects another configured provider.
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_MODEL_ID", "gpt-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    from groww_faq.config import get_llm_settings

    settings = get_llm_settings(cfg)
    assert settings["provider"] == "openai"
    assert settings["model"] == "gpt-test"
    try:
        selected = create_provider(cfg)
    except LLMProviderError as exc:
        # Optional SDKs are imported lazily; missing openai only fails here.
        assert "openai" in str(exc).lower()
    else:
        assert isinstance(selected, OpenAIProvider)

    # Missing keys/model fail clearly without exposing values.
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL_ID"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_MODEL_ID"):
        create_provider(cfg)
    monkeypatch.setenv("OPENAI_MODEL_ID", "gpt-test")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        create_provider(cfg)

    with pytest.raises(ValueError, match="Unknown LLM provider"):
        create_provider(cfg, "bogus")


def test_missing_optional_sdk_fails_only_when_that_provider_is_selected(monkeypatch):
    cfg = load_config()
    monkeypatch.setenv("GEMINI_MODEL_ID", "gemini-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name.startswith("google.generativeai"):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(LLMProviderError, match="google-generativeai"):
        create_provider(cfg, "gemini")

    # The default Groq path still works while the Gemini SDK is unavailable.
    monkeypatch.setenv("GROQ_MODEL_ID", "qwen/qwen3.8-27b")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")
    assert isinstance(create_provider(cfg, "groq"), GroqProvider)


# ---------------------------------------------------------------------------
# Generation service end-to-end with fakes / temporary artifacts
# ---------------------------------------------------------------------------


def test_factual_answer_is_grounded_cited_rendered_and_logged(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    embedder = FakeEmbedder(cfg["embedding"]["model_name"])
    collection = _large_cap_collection(passing=True)
    provider = FakeProvider([_valid_payload()])
    query = "What is the expense ratio of HDFC Large Cap Fund Direct Growth?"

    answer = answer_question(
        query,
        cfg=cfg,
        root=tmp_path,
        embedder=embedder,
        collection=collection,
        provider=provider,
        request_id="req_factual_001",
    )

    assert answer.route == "answer"
    assert answer.intent == "factual"
    assert answer.refusal_kind == ""
    assert answer.citation_url == LARGE_URL
    assert answer.last_updated == "2026-12-25"
    assert answer.body == "HDFC Large Cap Fund Direct Growth — Expense ratio: 1.00%."
    expected_rendered = (
        "HDFC Large Cap Fund Direct Growth — Expense ratio: 1.00%. "
        f"[Source]({LARGE_URL})\n\nLast updated from sources: 2026-12-25"
    )
    assert answer.rendered == expected_rendered
    assert answer.rendered.count("https://") == 1
    assert count_sentences(answer.body) <= 3
    assert answer.retrieved_chunk_ids == ["expense-large", "category-large"]
    assert answer.request_id == "req_factual_001"

    # Exact fact hints are rendered from the retrieved source chunk without an LLM call.
    assert provider.calls == []
    assert answer.provider == "groq"
    assert embedder.encoded == [[query]]

    # Retrieval log and generation log were both written under tmp_path.
    retrieval = _retrieval_log(tmp_path)
    assert len(retrieval) == 1 and retrieval[0]["request_id"] == "req_factual_001"
    log = _generation_log(tmp_path)
    assert len(log) == 1
    record = log[0]
    required = {
        "request_id",
        "timestamp",
        "provider",
        "model",
        "temperature",
        "query_preview",
        "intent",
        "retrieved_chunk_ids",
        "raw_llm_text",
        "parsed",
        "validation",
        "final_route",
        "final_rendered",
        "latency_ms",
    }
    assert required.issubset(record)
    assert record["request_id"] == "req_factual_001"
    assert record["provider"] == "groq"
    assert record["model"] == ""
    assert record["temperature"] == 0.0
    assert record["query_preview"] == query
    assert record["intent"] == "factual"
    assert record["retrieved_chunk_ids"] == ["expense-large", "category-large"]
    assert record["raw_llm_text"] is None
    assert record["parsed"] is None
    assert record["citation_url"] == LARGE_URL
    assert record["validation"]["valid"] is True
    assert all(record["validation"]["checks"].values())
    assert record["validation"]["last_updated"] == "2026-12-25"
    assert record["final_route"] == "answer"
    assert record["final_rendered"] == expected_rendered
    assert isinstance(record["latency_ms"], int)
    assert record["timestamp"].endswith("Z")


def test_plural_fund_manager_query_lists_all_four_schemes(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)

    managers = FakeCollection(
        {"__default__": [
            _item("manager-large", LARGE_SCHEME, "fund_manager", 0.91,
                  text="HDFC Large Cap Fund Direct Growth — Fund manager: Rahul Baijal."),
            _item("manager-flexi", FLEXI_SCHEME, "fund_manager", 0.90,
                  text="HDFC Flexi Cap Direct Plan Growth — Fund manager: Amit Ganatra."),
            _item("manager-elss", ELSS_SCHEME, "fund_manager", 0.89,
                  text="HDFC ELSS Tax Saver Fund Direct Plan Growth — Fund manager: Amar Kalkundrikar."),
            _item("manager-mid", MID_SCHEME, "fund_manager", 0.88,
                  text="HDFC Mid Cap Fund Direct Growth — Fund manager: Chirag Setalvad."),
        ]}
    )
    chunks_dir = tmp_path / "data" / "phase2_chunking"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    source_items = []
    for item in managers.responses["__default__"]:
        chunk_id, text, metadata, score = item
        source_items.append({
            "chunk_id": chunk_id,
            "scheme_name": metadata["scheme_name"],
            "fact_label": metadata["fact_label"],
            "text": text,
            "source_url": metadata["source_url"],
            "fetched_at": metadata["fetched_at"],
        })
    (chunks_dir / "chunks.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in source_items), encoding="utf-8"
    )

    answer = answer_question(
        "Who are the fund managers of all HDFC Mutual Fund schemes?",
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=managers,
        provider=FakeProvider(),
        request_id="req_multi_managers",
    )

    assert answer.route == "answer"
    assert "Rahul Baijal" in answer.body
    assert "Amit Ganatra" in answer.body
    assert "Amar Kalkundrikar" in answer.body
    assert "Chirag Setalvad" in answer.body
    assert answer.rendered.count("Source") == 4
    assert len(answer.retrieved_chunk_ids) == 4


def test_provider_exception_is_retried_once_then_succeeds(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    provider = FakeProvider([RuntimeError("temporary rate limit"), _valid_payload()])
    answer = answer_question(
        "What is the tax implication of HDFC Large Cap Fund Direct Growth?",
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=_large_cap_collection(),
        provider=provider,
    )
    assert answer.route == "answer"
    assert len(provider.calls) == 2
    record = _generation_log(tmp_path)[-1]
    assert record["final_route"] == "answer"
    assert record["provider_attempts"] == 2


def test_provider_failure_after_retry_returns_temporary_unavailable(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    provider = FakeProvider(
        [RuntimeError("service down with gsk-secret-key"), RuntimeError("still down")]
    )
    answer = answer_question(
        "What is the tax implication of HDFC Large Cap Fund Direct Growth?",
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=_large_cap_collection(),
        provider=provider,
    )
    assert answer.route == "refusal"
    assert answer.refusal_kind == "temporary_unavailable"
    assert len(provider.calls) == 2
    assert "temporarily unable" in answer.rendered
    assert LARGE_URL in answer.rendered
    assert "Facts-only. No investment advice." in answer.rendered
    record = _generation_log(tmp_path)[-1]
    assert record["final_route"] == "refusal"
    assert record["refusal_kind"] == "temporary_unavailable"
    assert record["raw_llm_text"] is None
    assert record["provider_attempts"] == 2
    assert "still down" in record["error"]
    assert "gsk-secret-key" not in record["error"]


def test_invalid_json_triggers_one_repair_retry_with_feedback(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    provider = FakeProvider(["this is not json", _valid_payload()])
    answer = answer_question(
        "What is the tax implication of HDFC Large Cap Fund Direct Growth?",
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=_large_cap_collection(),
        provider=provider,
    )
    assert answer.route == "answer"
    assert len(provider.calls) == 2
    repair_prompt = provider.calls[1]["user_prompt"]
    assert "VALIDATION FEEDBACK" in repair_prompt
    assert "not valid JSON" in repair_prompt or "did not contain" in repair_prompt
    record = _generation_log(tmp_path)[-1]
    assert record["final_route"] == "answer"
    assert record["provider_attempts"] == 2


def test_invalid_citation_or_advice_gets_one_repair_then_not_found(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)

    # Invalid citation on first attempt, valid on repair.
    bad_citation = _valid_payload(citation_url=FLEXI_URL)
    repair_provider = FakeProvider([bad_citation, _valid_payload()])
    repaired = answer_question(
        "What is the tax implication of HDFC Large Cap Fund Direct Growth?",
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=_large_cap_collection(),
        provider=repair_provider,
    )
    assert repaired.route == "answer"
    assert len(repair_provider.calls) == 2
    assert "citation_url must come from" in repair_provider.calls[1]["user_prompt"]

    # Advisory output twice -> deterministic not-found fallback.
    bad_advice = _valid_payload(answer="You should buy this fund right now.")
    advice_provider = FakeProvider([bad_advice, bad_advice])
    fallback = answer_question(
        "What is the tax implication of HDFC Large Cap Fund Direct Growth?",
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=_large_cap_collection(),
        provider=advice_provider,
    )
    assert fallback.route == "not_found"
    assert fallback.refusal_kind == "validation_failed"
    assert len(advice_provider.calls) == 2
    assert "couldn't find that" in fallback.rendered
    assert LARGE_URL in fallback.rendered
    record = _generation_log(tmp_path)[-1]
    assert record["final_route"] == "not_found"
    assert record["refusal_kind"] == "validation_failed"
    assert record["validation"]["valid"] is False
    assert record["validation"]["checks"]["no_advice_or_performance"] is False


def test_model_not_found_route_is_rendered_deterministically_without_repair(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    provider = FakeProvider([_valid_payload(route="not_found", answer="No idea")])
    answer = answer_question(
        "What is the tax implication of HDFC Large Cap Fund Direct Growth?",
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=_large_cap_collection(),
        provider=provider,
    )
    assert answer.route == "not_found"
    assert answer.refusal_kind == "llm_not_found"
    assert len(provider.calls) == 1
    assert "No idea" not in answer.rendered
    assert LARGE_URL in answer.rendered
    assert _generation_log(tmp_path)[-1]["final_route"] == "not_found"


def test_low_confidence_gate_returns_not_found_without_provider(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    embedder = FakeEmbedder(cfg["embedding"]["model_name"])
    collection = _large_cap_collection(passing=False)
    # No provider injected and no API key configured: must not be needed.
    answer = answer_question(
        "What is the expense ratio of HDFC Large Cap Fund Direct Growth?",
        cfg=cfg,
        root=tmp_path,
        embedder=embedder,
        collection=collection,
        request_id="req_gate_fail",
    )
    assert answer.route == "not_found"
    assert answer.refusal_kind == "retrieval_gate"
    assert "couldn't find that" in answer.rendered
    assert LARGE_URL in answer.rendered
    assert "Facts-only. No investment advice." in answer.rendered
    assert _retrieval_log(tmp_path)[-1]["request_id"] == "req_gate_fail"
    assert _retrieval_log(tmp_path)[-1]["gate_passed"] is False
    record = _generation_log(tmp_path)[-1]
    assert record["request_id"] == "req_gate_fail"
    assert record["intent"] == "factual"
    assert record["retrieved_chunk_ids"] == []
    assert record["raw_llm_text"] is None
    assert record["parsed"] is None
    assert record["final_route"] == "not_found"
    assert record["refusal_kind"] == "retrieval_gate"


def test_opinion_performance_and_out_of_scope_refusals_skip_retrieval_and_llm(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    provider = FakeProvider([])

    opinion = answer_question(
        "Should I buy HDFC Flexi Cap Direct Plan Growth?",
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=_large_cap_collection(),
        provider=provider,
        request_id="req_opinion",
    )
    assert opinion.route == "refusal"
    assert opinion.intent == "opinion_or_portfolio"
    assert opinion.refusal_kind == "opinion_or_portfolio"
    assert AMC_URL in opinion.rendered
    assert "Facts-only. No investment advice." in opinion.rendered

    # Performance refusal links to the scheme's approved page when one is named.
    performance = answer_question(
        "What is the 5-year return of HDFC Mid Cap Fund?",
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=_large_cap_collection(),
        provider=provider,
        request_id="req_performance",
    )
    assert performance.route == "refusal"
    assert performance.intent == "performance"
    assert performance.refusal_kind == "performance"
    assert MID_URL in performance.rendered
    assert "factsheet" in performance.rendered
    assert "Facts-only. No investment advice." in performance.rendered

    scope = answer_question(
        "Tell me a joke",
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=_large_cap_collection(),
        provider=provider,
        request_id="req_scope",
    )
    assert scope.route == "refusal"
    assert scope.intent == "out_of_scope"
    assert scope.refusal_kind == "out_of_scope"
    assert "facts-only assistant" in scope.rendered
    assert "Facts-only. No investment advice." in scope.rendered

    assert provider.calls == []
    assert not (tmp_path / "data/phase5_retrieval/retrieval_log.jsonl").exists()

    records = _generation_log(tmp_path)
    assert [r["request_id"] for r in records] == [
        "req_opinion",
        "req_performance",
        "req_scope",
    ]
    assert [r["final_route"] for r in records] == ["refusal", "refusal", "refusal"]
    assert [r["intent"] for r in records] == [
        "opinion_or_portfolio",
        "performance",
        "out_of_scope",
    ]
    for record in records:
        assert record["retrieved_chunk_ids"] == []
        assert record["raw_llm_text"] is None
        assert record["parsed"] is None
        assert record["final_rendered"]
        assert record["latency_ms"] >= 0


def test_pii_refusal_is_logged_minimally_without_echo_or_retrieval(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    embedder = FakeEmbedder(cfg["embedding"]["model_name"])
    provider = FakeProvider([])
    query = "My PAN is ABCDE1234F, check my account"
    answer = answer_question(
        query,
        cfg=cfg,
        root=tmp_path,
        embedder=embedder,
        collection=_large_cap_collection(),
        provider=provider,
        request_id="req_pii_001",
    )
    assert answer.route == "pii_refusal"
    assert answer.intent == "pii"
    assert answer.refusal_kind == "pii"
    assert answer.request_id == "req_pii_001"
    assert "ABCDE1234F" not in answer.rendered
    assert "can't accept or store" in answer.rendered
    assert provider.calls == []
    assert embedder.encoded == []
    assert not (tmp_path / "data/phase5_retrieval/retrieval_log.jsonl").exists()

    raw_log = (tmp_path / "data/phase6_generation/generation_log.jsonl").read_text(
        encoding="utf-8"
    )
    assert "ABCDE1234F" not in raw_log
    assert "check my account" not in raw_log
    records = _generation_log(tmp_path)
    assert len(records) == 1
    assert set(records[0]) == {"request_id", "timestamp", "route", "pii_types"}
    assert records[0]["request_id"] == "req_pii_001"
    assert records[0]["route"] == "pii_refusal"
    assert records[0]["pii_types"] == ["pan"]
    assert records[0]["timestamp"].endswith("Z")


def test_multiple_pii_types_are_logged_without_values(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    query = "My Aadhaar is 1234 5678 9012 and phone 9876543210, email me@example.com"
    answer = answer_question(
        query,
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=_large_cap_collection(),
        provider=FakeProvider([]),
    )
    assert answer.route == "pii_refusal"
    record = _generation_log(tmp_path)[-1]
    assert set(record) == {"request_id", "timestamp", "route", "pii_types"}
    assert record["pii_types"] == ["aadhaar", "email", "phone"]
    raw_log = (tmp_path / "data/phase6_generation/generation_log.jsonl").read_text(
        encoding="utf-8"
    )
    for secret in ("1234 5678 9012", "9876543210", "me@example.com"):
        assert secret not in raw_log


def test_missing_provider_config_on_factual_path_degrades_to_temporary_unavailable(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    # No provider injected and all provider env vars are unset by the fixture.
    answer = answer_question(
        "What is the tax implication of HDFC Large Cap Fund Direct Growth?",
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=_large_cap_collection(),
        request_id="req_missing_key",
    )
    assert answer.route == "refusal"
    assert answer.refusal_kind == "temporary_unavailable"
    assert "temporarily unable" in answer.rendered
    assert LARGE_URL in answer.rendered
    record = _generation_log(tmp_path)[-1]
    assert record["request_id"] == "req_missing_key"
    assert record["final_route"] == "refusal"
    assert record["refusal_kind"] == "temporary_unavailable"
    assert "GROQ" in record["error"]


def test_configured_official_education_and_factsheet_urls_are_used(tmp_path):
    cfg = _make_cfg(tmp_path)
    _write_embedding_manifest(tmp_path, cfg)
    cfg["guardrails"] = {
        "education_url": "https://groww.in/mutual-funds",
        "factsheet_url_template": "https://groww.in/mutual-funds/{source_id}/factsheet",
    }
    opinion = answer_question(
        "Should I buy HDFC Mid Cap Fund?",
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=_large_cap_collection(),
        provider=FakeProvider([]),
    )
    assert "https://groww.in/mutual-funds)" in opinion.rendered

    performance = answer_question(
        "What is the 5-year return of HDFC Mid Cap Fund?",
        cfg=cfg,
        root=tmp_path,
        embedder=FakeEmbedder(cfg["embedding"]["model_name"]),
        collection=_large_cap_collection(),
        provider=FakeProvider([]),
    )
    assert (
        f"https://groww.in/mutual-funds/{SOURCE_BY_NAME[MID_SCHEME].source_id}/factsheet"
        in performance.rendered
    )


def test_cli_ask_prints_rendered_answer_and_handles_errors(monkeypatch, capsys):
    from groww_faq import cli
    from groww_faq.generation import service

    calls: list[str] = []

    def fake_answer(question: str):
        calls.append(question)
        return service.Answer(
            route="refusal",
            body="Polite refusal body.",
            rendered="Polite refusal body. Facts-only. No investment advice.",
        )

    monkeypatch.setattr(service, "answer_question", fake_answer)
    assert cli.main(["ask", "Tell me a joke"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "Polite refusal body. Facts-only. No investment advice."
    assert calls == ["Tell me a joke"]

    def failing_answer(question: str):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(service, "answer_question", failing_answer)
    assert cli.main(["ask", "What is the expense ratio?"]) == 1
    captured = capsys.readouterr()
    assert "simulated failure" in captured.err
    assert captured.out == ""
