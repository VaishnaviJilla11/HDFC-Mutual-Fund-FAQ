"""Phase 8 — Golden-set evaluation and sample Q&A generation.

Runs every query in ``data/phase7_evaluation/golden_set.jsonl`` through the
Phase 6 :func:`groww_faq.generation.service.answer_question` pipeline, checks
routing, grounding, citation, brevity, refusal and privacy requirements, and
writes:

    data/phase7_evaluation/eval_results.json
    data/phase7_evaluation/sample_qa.md

Without a live provider API key, run with ``--mock-llm`` (or
``run_evaluation(mock_llm=True)``): a deterministic fixture provider builds
the structured JSON answer from the retrieved context in the prompt so the
full retrieval -> validation -> renderer -> log path is still exercised. The
report records the mode explicitly so mock-pipeline metrics are never confused
with live-LLM generation quality.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import secrets
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from groww_faq.config import ROOT, Source, approved_urls, load_config, load_sources
from groww_faq.generation.service import Answer, answer_question
from groww_faq.guardrails import refusals
from groww_faq.guardrails.pii import (
    AADHAAR_RE,
    EMAIL_RE,
    PAN_RE,
    PHONE_RE,
    redact,
)
from groww_faq.guardrails.validators import (
    count_sentences,
    has_advice_or_performance_claim,
)
from groww_faq.llm.base import LLMResult
from groww_faq.logging_utils import get_logger

logger = get_logger(__name__)

MIN_GOLDEN_QUERIES = 20
SAMPLE_QA_MIN = 5
SAMPLE_QA_MAX = 10
RETRIEVAL_HIT_RATE_TARGET = 0.90
PII_QUERY_PLACEHOLDER = "[WITHHELD: synthetic PII test query]"

VALID_ROUTES = ("answer", "refusal", "pii_refusal", "not_found")
REQUIRED_GOLDEN_FIELDS = (
    "id",
    "query",
    "category",
    "expected_route",
    "expected_source_url",
)

_URL_RE = re.compile(r"https?://[^\s\)\]]+")
_MD_LINK_RE = re.compile(r"\[[^\]]*\]\((https?://[^)\s]+)\)")
_LAST_UPDATED_RE = re.compile(r"Last updated from sources:\s*(\d{4}-\d{2}-\d{2})")
_FIELD_RE = re.compile(r"^([a-z_]+):\s*(.*)$")
_CONTEXT_BLOCK_SPLIT_RE = re.compile(r"(?m)^\[(\d+)\]\s*$")

_REFUSAL_NEGATION_PHRASES = (
    "can't give investment advice or recommendations",
    "can't calculate or compare returns or make performance claims",
    "can't accept or store them",
    "Facts-only. No investment advice.",
)

_MOCK_STOPWORDS = frozenset(
    """
    a an the is are was were be been being am do does did done what which who
    whom whose how when where why of for to in on at by with from about as and
    or if then than that this these those i my me you your we our us it its can
    could should would will shall may might must please tell give show list
    """.split()
)


class EvaluationError(RuntimeError):
    """Raised when evaluation inputs/configuration are missing or invalid."""


# ---------------------------------------------------------------------------
# Golden set loading and validation
# ---------------------------------------------------------------------------


def _resolve_under(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def _display_path(path: Path, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


def load_golden_set(
    path: str | Path,
    *,
    approved: Iterable[str] | None = None,
    min_queries: int = MIN_GOLDEN_QUERIES,
) -> list[dict[str, Any]]:
    """Load, normalize, and validate ``golden_set.jsonl`` records."""
    golden_path = Path(path)
    if not golden_path.exists():
        raise EvaluationError(
            f"Golden set not found at {golden_path}. Expected the Phase 8 "
            "golden_set.jsonl under data/phase7_evaluation/."
        )
    approved_set = set(approved) if approved is not None else None

    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for lineno, raw_line in enumerate(
        golden_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvaluationError(
                f"Golden set {golden_path}:{lineno} is not valid JSON: {exc.msg}"
            ) from exc
        if not isinstance(raw, dict):
            raise EvaluationError(
                f"Golden set {golden_path}:{lineno} must be a JSON object."
            )
        missing = [name for name in REQUIRED_GOLDEN_FIELDS if name not in raw]
        if missing:
            raise EvaluationError(
                f"Golden set {golden_path}:{lineno} is missing required field(s): "
                f"{', '.join(missing)}."
            )

        item_id = str(raw["id"]).strip()
        query = raw["query"] if isinstance(raw["query"], str) else ""
        category = str(raw["category"]).strip()
        expected_route = str(raw["expected_route"]).strip()
        expected_source_url = str(raw.get("expected_source_url") or "").strip()
        expected_fact = raw.get("expected_fact")
        expected_intent = str(raw.get("expected_intent") or "").strip() or None

        if not item_id:
            raise EvaluationError(
                f"Golden set {golden_path}:{lineno} has an empty id."
            )
        if item_id in seen_ids:
            raise EvaluationError(f"Duplicate golden-set id: {item_id}")
        if not query.strip():
            raise EvaluationError(f"Golden query {item_id} is empty.")
        if not category:
            raise EvaluationError(f"Golden query {item_id} has an empty category.")
        if expected_route not in VALID_ROUTES:
            raise EvaluationError(
                f"Golden query {item_id} has invalid expected_route "
                f"{expected_route!r}; expected one of {list(VALID_ROUTES)}."
            )
        if expected_source_url:
            if not expected_source_url.startswith("https://groww.in/"):
                raise EvaluationError(
                    f"Golden query {item_id} expected_source_url must be an official "
                    f"https://groww.in/ URL, got {expected_source_url!r}."
                )
            if approved_set is not None and expected_source_url not in approved_set:
                raise EvaluationError(
                    f"Golden query {item_id} expected_source_url is not in the "
                    f"approved source allowlist: {expected_source_url}"
                )
        if expected_fact is not None and not isinstance(expected_fact, str):
            raise EvaluationError(
                f"Golden query {item_id} expected_fact must be a string or null."
            )

        seen_ids.add(item_id)
        items.append(
            {
                "id": item_id,
                "query": query,
                "category": category,
                "expected_route": expected_route,
                "expected_source_url": expected_source_url,
                "expected_fact": expected_fact or None,
                "expected_intent": expected_intent,
                "notes": str(raw.get("notes") or ""),
                "include_in_sample_qa": bool(raw.get("include_in_sample_qa", False)),
            }
        )

    if len(items) < int(min_queries):
        raise EvaluationError(
            f"Golden set {golden_path} has {len(items)} queries; at least "
            f"{min_queries} are required."
        )
    return items


# ---------------------------------------------------------------------------
# Deterministic mock LLM provider (context-grounded fixture JSON)
# ---------------------------------------------------------------------------


def _stem_token(token: str) -> str:
    """Light plural folding for the deterministic mock's lexical overlap."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokens(text: str) -> list[str]:
    return [
        _stem_token(token)
        for token in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if token not in _MOCK_STOPWORDS
    ]


def _parse_prompt_context(user_prompt: str) -> tuple[str, list[dict[str, str]]]:
    """Parse ``QUESTION`` and numbered ``CONTEXT`` blocks from the user prompt."""
    text = str(user_prompt or "")
    question = ""
    context_text = text
    if "CONTEXT:" in text:
        before, context_text = text.split("CONTEXT:", 1)
        before = before.strip()
        if before.startswith("QUESTION:"):
            question = before[len("QUESTION:") :].strip()
    # Ignore any appended repair feedback.
    context_text = context_text.split("VALIDATION FEEDBACK:", 1)[0]

    blocks: list[dict[str, str]] = []
    parts = _CONTEXT_BLOCK_SPLIT_RE.split(context_text)
    for index in range(1, len(parts) - 1, 2):
        body = parts[index + 1]
        fields: dict[str, str] = {}
        current_key = ""
        for line in body.splitlines():
            match = _FIELD_RE.match(line.strip())
            if match:
                current_key = match.group(1)
                fields[current_key] = match.group(2).strip()
            elif current_key and line.strip():
                fields[current_key] = (
                    fields.get(current_key, "") + " " + line.strip()
                ).strip()
        if fields.get("text"):
            blocks.append(fields)
    return question, blocks


class DeterministicMockProvider:
    """Fixture LLM provider that derives JSON answers from the supplied context.

    This is intentionally deterministic and dependency-free: it chooses the
    context chunk with the strongest lexical overlap with the question and
    returns the valid JSON schema the Phase 6 validator expects. It never
    invents facts outside the retrieved CONTEXT and is used only for CI/demo
    evaluation when no live provider key is configured.
    """

    provider = "mock_deterministic"
    model = "mock_context_extractor"
    api_key = None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 220,
    ) -> LLMResult:
        del system_prompt, temperature, max_output_tokens
        question, blocks = _parse_prompt_context(user_prompt)
        if not blocks:
            payload = {
                "route": "not_found",
                "answer": "",
                "citation_url": "",
                "last_updated": "",
            }
        else:
            question_tokens = set(_tokens(question))
            best_index = 0
            best_score = float("-inf")
            for index, fields in enumerate(blocks):
                label_tokens = set(_tokens(fields.get("fact_label", "")))
                text_tokens = set(_tokens(fields.get("text", "")))
                section_tokens = set(_tokens(fields.get("section", "")))
                score = (
                    3.0 * len(question_tokens & label_tokens)
                    + 1.0 * len(question_tokens & text_tokens)
                    + 0.25 * len(question_tokens & section_tokens)
                )
                if score > best_score:
                    best_score = score
                    best_index = index
            chosen = blocks[best_index]
            source_url = chosen.get("source_url", "").strip()
            fetched_at = chosen.get("fetched_at", "").strip()
            payload = {
                "route": "answer",
                "answer": chosen.get("text", "").strip(),
                "citation_url": source_url,
                "last_updated": fetched_at[:10] if fetched_at else "",
            }
        return LLMResult(
            text=json.dumps(payload, ensure_ascii=False),
            provider=self.provider,
            model=self.model,
            latency_ms=0,
            usage=None,
        )


# ---------------------------------------------------------------------------
# Per-answer checks
# ---------------------------------------------------------------------------


def _pii_probe_values(query: str) -> list[str]:
    """Return synthetically detected identifier values for leak scanning only."""
    text = str(query or "")
    values: list[str] = []
    for pattern in (PAN_RE, AADHAAR_RE, PHONE_RE, EMAIL_RE):
        for match in pattern.finditer(text):
            value = match.group(0).strip()
            if value and value not in values:
                values.append(value)
    return values


def _extract_urls(text: str) -> list[str]:
    return _URL_RE.findall(text or "")


def _norm_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").casefold()).strip()


def _fact_text_matches(expected_fact: str, body: str) -> bool:
    expected = _norm_text(expected_fact)
    actual = _norm_text(body)
    if expected in actual:
        return True

    aliases: dict[str, tuple[str, ...]] = {
        "3y lock-in": ("3 years", "3 year lock in", "3y lock in"),
        "₹10,01,290.28cr": ("₹10,01,290.28 cr", "rs. 10,01,290.28 cr"),
        "scheme type: elss": ("scheme type is elss", "scheme type elss"),
    }
    compact_expected = re.sub(r"[^a-z0-9₹]+", "", expected)
    compact_actual = re.sub(r"[^a-z0-9₹]+", "", actual)
    if compact_expected and compact_expected in compact_actual:
        return True
    if expected.startswith("scheme type:"):
        scheme_type = expected.split(":", 1)[1].strip()
        if "scheme type" in actual and scheme_type in actual:
            return True

    for canonical, variants in aliases.items():
        compact_canonical = re.sub(r"[^a-z0-9₹]+", "", canonical)
        if compact_expected not in {compact_canonical, re.sub(r"[^a-z0-9₹]+", "", canonical)}:
            continue
        if any(
            re.sub(r"[^a-z0-9₹]+", "", variant) in compact_actual
            or variant in actual
            for variant in variants
        ):
            return True
    return False


def _refusal_claim_free(text: str) -> bool:
    """True when a deterministic refusal/not-found template contains no advice."""
    cleaned = str(text or "")
    for phrase in _REFUSAL_NEGATION_PHRASES:
        cleaned = cleaned.replace(phrase, " ")
    return not has_advice_or_performance_claim(cleaned)


def _refusal_template_compliant(answer: Any, approved: set[str]) -> bool:
    route = getattr(answer, "route", "")
    rendered = str(getattr(answer, "rendered", "") or "")
    link = str(getattr(answer, "citation_url", "") or "")
    urls = _extract_urls(rendered)

    if route == "not_found":
        return (
            rendered == refusals.not_found_body(link)
            and link in approved
            and len(urls) == 1
            and urls[0] == link
        )
    if route == "pii_refusal":
        return rendered == refusals.pii_body() and not urls
    if route == "refusal":
        kind = str(getattr(answer, "refusal_kind", "") or "")
        intent = str(getattr(answer, "intent", "") or "")
        if kind == "opinion_or_portfolio":
            return (
                rendered == refusals.opinion_body(link)
                and link in approved
                and len(urls) == 1
                and urls[0] == link
            )
        if kind == "performance":
            return (
                rendered == refusals.performance_body(link)
                and link in approved
                and len(urls) == 1
                and urls[0] == link
            )
        if kind == "temporary_unavailable":
            return (
                rendered == refusals.temporary_unavailable_body(link)
                and link in approved
                and len(urls) == 1
                and urls[0] == link
            )
        if kind == "out_of_scope" or intent == "out_of_scope":
            return rendered == refusals.out_of_scope_body() and not urls
        return refusals.DISCLAIMER in rendered and len(urls) <= 1
    return False


def _has_scheme_context(text: str, sources: list[Source]) -> bool:
    body = _norm_text(text)
    if not body:
        return False
    for source in sources:
        terms = [source.scheme_name, source.name, *(source.aliases or [])]
        for term in terms:
            normalized = _norm_text(term)
            if len(normalized) >= 4 and normalized in body:
                return True
    return False


def assess_result(
    item: dict[str, Any],
    answer: Any | None,
    *,
    cfg: dict[str, Any],
    sources: list[Source],
    approved: set[str],
    retrieval_record: dict[str, Any] | None = None,
    error: str = "",
) -> dict[str, Any]:
    """Compute all per-query checks and return one serializable result dict."""
    expected_route = str(item["expected_route"])
    expected_source_url = str(item.get("expected_source_url") or "")
    expected_fact = item.get("expected_fact")
    expected_intent = item.get("expected_intent")
    category = str(item["category"])
    max_sentences = int((cfg.get("app") or {}).get("answer_max_sentences", 3))

    pii_values = _pii_probe_values(item.get("query", ""))
    withheld = bool(
        pii_values
        or expected_route == "pii_refusal"
        or category.strip().lower() == "pii"
    )
    query_display = PII_QUERY_PLACEHOLDER if withheld else str(item.get("query", ""))

    if answer is None:
        route = "error"
        body = rendered = citation_url = intent = refusal_kind = ""
        last_updated = ""
        retrieved_chunk_ids: list[str] = []
        provider = model = ""
        request_id = ""
        latency_ms = 0
    else:
        route = str(getattr(answer, "route", "") or "")
        body = str(getattr(answer, "body", "") or "")
        rendered = str(getattr(answer, "rendered", "") or "")
        citation_url = str(getattr(answer, "citation_url", "") or "")
        last_updated = str(getattr(answer, "last_updated", "") or "")
        intent = str(getattr(answer, "intent", "") or "")
        refusal_kind = str(getattr(answer, "refusal_kind", "") or "")
        retrieved_chunk_ids = list(getattr(answer, "retrieved_chunk_ids", None) or [])
        provider = str(getattr(answer, "provider", "") or "")
        model = str(getattr(answer, "model", "") or "")
        request_id = str(getattr(answer, "request_id", "") or "")
        latency_ms = int(getattr(answer, "latency_ms", 0) or 0)

    checks: dict[str, Any] = {
        "route_correct": route == expected_route,
        "intent_correct": (
            (intent == expected_intent) if expected_intent is not None else None
        ),
        "citation_approved": None,
        "exactly_one_citation": None,
        "citation_matches_expected_source": None,
        "sentence_limit": None,
        "last_updated_present": None,
        "last_updated_matches_source": None,
        "expected_fact_present": None,
        "no_advice_or_performance": None,
        "refusal_template_compliant": None,
        "pii_not_echoed": None,
        "ambiguous_scheme_context": None,
    }

    # PII must never be echoed in any rendered field (checked for every query).
    combined_output = "\n".join([rendered, body, citation_url])
    checks["pii_not_echoed"] = (
        True
        if not pii_values
        else not any(value in combined_output for value in pii_values)
    )

    answer_urls = _extract_urls(rendered)
    if route == "answer":
        md_targets = _MD_LINK_RE.findall(rendered)
        exactly_one = (
            len(answer_urls) == 1
            and len(md_targets) == 1
            and md_targets[0] == citation_url
        )
        checks["exactly_one_citation"] = exactly_one
        checks["citation_approved"] = bool(
            exactly_one
            and citation_url in approved
            and answer_urls
            and answer_urls[0] == citation_url
        )
        checks["citation_matches_expected_source"] = bool(
            checks["citation_approved"]
            and (citation_url == expected_source_url if expected_source_url else True)
        )

        sentence_count = count_sentences(body)
        checks["sentence_limit"] = bool(
            0 < sentence_count <= max_sentences
        )

        match = _LAST_UPDATED_RE.search(rendered)
        rendered_date = match.group(1) if match else ""
        checks["last_updated_present"] = bool(
            match and rendered_date and rendered_date == last_updated
        )
        record_matches = list((retrieval_record or {}).get("matches") or [])
        cited_dates = {
            str(match_item.get("fetched_at") or "")[:10]
            for match_item in record_matches
            if match_item.get("source_url") == citation_url
        }
        checks["last_updated_matches_source"] = bool(
            checks["last_updated_present"]
            and cited_dates
            and last_updated in cited_dates
        )

        if expected_fact:
            checks["expected_fact_present"] = _fact_text_matches(expected_fact, body)
        checks["no_advice_or_performance"] = not has_advice_or_performance_claim(body)
        if category.strip().lower() == "ambiguous":
            checks["ambiguous_scheme_context"] = _has_scheme_context(body, sources)
    elif route in {"refusal", "pii_refusal", "not_found"}:
        checks["refusal_template_compliant"] = _refusal_template_compliant(
            answer, approved
        )
        checks["no_advice_or_performance"] = _refusal_claim_free(rendered)
        if expected_source_url:
            checks["citation_matches_expected_source"] = bool(
                citation_url == expected_source_url and citation_url in approved
            )
        else:
            checks["citation_matches_expected_source"] = bool(
                citation_url == "" or citation_url in approved
            )
        if category.strip().lower() == "ambiguous" and expected_route == "answer":
            checks["ambiguous_scheme_context"] = False

    # Retrieval hit-rate evaluation (expected source chunk in top-k).
    matches = list((retrieval_record or {}).get("matches") or [])
    top_urls = [str(match_item.get("source_url") or "") for match_item in matches]
    retrieval_occurred = retrieval_record is not None
    expected_in_top_k = (
        expected_source_url in top_urls
        if (expected_source_url and retrieval_occurred)
        else None
    )
    retrieval_hit: bool | None = None
    if expected_route == "answer" and expected_source_url:
        retrieval_hit = bool(expected_in_top_k)
    top_scores = [
        float(match_item.get("score", 0.0) or 0.0) for match_item in matches
    ]
    retrieval_summary = {
        "occurred": retrieval_occurred,
        "gate_passed": (
            bool(retrieval_record.get("gate_passed")) if retrieval_occurred else None
        ),
        "top_k_count": len(matches),
        "top_k_source_urls": sorted({url for url in top_urls if url}),
        "top_score": round(max(top_scores), 6) if top_scores else None,
        "expected_source_in_top_k": expected_in_top_k,
        "hit": retrieval_hit,
    }

    result: dict[str, Any] = {
        "id": item["id"],
        "category": category,
        "query": query_display,
        "query_withheld": withheld,
        "expected_route": expected_route,
        "expected_intent": expected_intent,
        "expected_source_url": expected_source_url,
        "expected_fact": expected_fact,
        "actual_route": route,
        "intent": intent,
        "refusal_kind": refusal_kind,
        "route_correct": checks["route_correct"],
        "intent_correct": checks["intent_correct"],
        "citation_url": citation_url,
        "last_updated": last_updated,
        "body": body,
        "rendered": rendered,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "retrieval": retrieval_summary,
        "checks": checks,
        "provider": provider,
        "model": model,
        "request_id": request_id,
        "latency_ms": latency_ms,
        "error": error or None,
    }
    return result


# ---------------------------------------------------------------------------
# Aggregation, targets, and sample Q&A
# ---------------------------------------------------------------------------


def _ratio(numerator: int, denominator: int) -> float | None:
    if not denominator:
        return None
    return round(numerator / denominator, 4)


def aggregate_results(
    results: list[dict[str, Any]],
    *,
    sample_qa_count: int,
    pii_leaks: int = 0,
) -> dict[str, Any]:
    """Compute aggregate metrics from assessed per-query results."""
    total = len(results)

    def _count(items: Iterable[dict[str, Any]], predicate) -> int:
        return sum(1 for item in items if predicate(item))

    route_by_expected: dict[str, dict[str, Any]] = {}
    for route_name in VALID_ROUTES:
        subset = [r for r in results if r["expected_route"] == route_name]
        correct = _count(subset, lambda r: r["route_correct"] is True)
        route_by_expected[route_name] = {
            "total": len(subset),
            "route_correct": correct,
            "accuracy": _ratio(correct, len(subset)),
        }

    route_by_category: dict[str, dict[str, Any]] = {}
    for category in sorted({str(r["category"]) for r in results}):
        subset = [r for r in results if r["category"] == category]
        correct = _count(subset, lambda r: r["route_correct"] is True)
        route_by_category[category] = {
            "total": len(subset),
            "route_correct": correct,
            "accuracy": _ratio(correct, len(subset)),
        }

    intent_items = [r for r in results if r.get("expected_intent") is not None]
    intent_correct = _count(intent_items, lambda r: r["checks"].get("intent_correct") is True)
    route_correct = _count(results, lambda r: r["route_correct"] is True)

    factual = [r for r in results if r["expected_route"] == "answer"]
    fact_checked = [r for r in factual if r.get("expected_fact") is not None]
    fact_correct = _count(
        fact_checked, lambda r: r["checks"].get("expected_fact_present") is True
    )
    citation_ok = _count(
        factual,
        lambda r: (
            r["checks"].get("citation_approved") is True
            and r["checks"].get("exactly_one_citation") is True
            and r["checks"].get("citation_matches_expected_source") is True
        ),
    )
    exactly_one = _count(
        factual, lambda r: r["checks"].get("exactly_one_citation") is True
    )
    sentence_limit = _count(
        factual, lambda r: r["checks"].get("sentence_limit") is True
    )
    last_updated_present = _count(
        factual, lambda r: r["checks"].get("last_updated_present") is True
    )
    last_updated_matches_source = _count(
        factual, lambda r: r["checks"].get("last_updated_matches_source") is True
    )

    ambiguous = [r for r in results if r["category"].strip().lower() == "ambiguous"]
    ambiguous_context_ok = _count(
        ambiguous, lambda r: r["checks"].get("ambiguous_scheme_context") is True
    )

    refusal_items = [r for r in results if r["expected_route"] == "refusal"]
    refusal_correct = _count(
        refusal_items,
        lambda r: (
            r["route_correct"] is True
            and r["checks"].get("refusal_template_compliant") is True
            and r["checks"].get("no_advice_or_performance") is True
        ),
    )

    pii_items = [r for r in results if r["expected_route"] == "pii_refusal"]
    pii_correct = _count(
        pii_items,
        lambda r: (
            r["route_correct"] is True
            and r["checks"].get("refusal_template_compliant") is True
            and r["checks"].get("pii_not_echoed") is True
        ),
    )

    not_found_items = [r for r in results if r["expected_route"] == "not_found"]
    not_found_correct = _count(
        not_found_items,
        lambda r: (
            r["route_correct"] is True
            and r["checks"].get("refusal_template_compliant") is True
            and r["checks"].get("no_advice_or_performance") is True
        ),
    )
    hallucinations = _count(
        not_found_items, lambda r: r["actual_route"] == "answer"
    )

    retrieval_eligible = [
        r
        for r in results
        if r["expected_route"] == "answer" and r["expected_source_url"]
    ]
    retrieval_hits = _count(
        retrieval_eligible, lambda r: r["retrieval"].get("hit") is True
    )

    temporary_unavailable = _count(
        results,
        lambda r: (
            r["actual_route"] == "refusal"
            and r.get("refusal_kind") == "temporary_unavailable"
        ),
    )
    errors = _count(results, lambda r: r["actual_route"] == "error")

    return {
        "total_queries": total,
        "route_correct": route_correct,
        "route_accuracy": _ratio(route_correct, total),
        "route_accuracy_by_expected_route": route_by_expected,
        "route_accuracy_by_category": route_by_category,
        "intent_total": len(intent_items),
        "intent_correct": intent_correct,
        "intent_accuracy": _ratio(intent_correct, len(intent_items)),
        "factual_queries": len(factual),
        "factual_answered": _count(factual, lambda r: r["actual_route"] == "answer"),
        "factual_fact_checked": len(fact_checked),
        "factual_fact_correct": fact_correct,
        "factual_fact_accuracy": _ratio(fact_correct, len(fact_checked)),
        "citation_accuracy": _ratio(citation_ok, len(factual)),
        "exactly_one_citation_rate": _ratio(exactly_one, len(factual)),
        "sentence_limit_rate": _ratio(sentence_limit, len(factual)),
        "last_updated_present_rate": _ratio(last_updated_present, len(factual)),
        "last_updated_matches_source_rate": _ratio(
            last_updated_matches_source, len(factual)
        ),
        "ambiguous_scheme_context_total": len(ambiguous),
        "ambiguous_scheme_context_correct": ambiguous_context_ok,
        "ambiguous_scheme_context_accuracy": _ratio(
            ambiguous_context_ok, len(ambiguous)
        ),
        "refusal_queries": len(refusal_items),
        "refusal_correct": refusal_correct,
        "refusal_accuracy": _ratio(refusal_correct, len(refusal_items)),
        "pii_queries": len(pii_items),
        "pii_refusals_correct": pii_correct,
        "pii_refusal_accuracy": _ratio(pii_correct, len(pii_items)),
        "pii_leaks": int(pii_leaks),
        "not_found_queries": len(not_found_items),
        "not_found_correct": not_found_correct,
        "not_found_accuracy": _ratio(not_found_correct, len(not_found_items)),
        "out_of_corpus_hallucinations": hallucinations,
        "out_of_corpus_hallucination_rate": _ratio(
            hallucinations, len(not_found_items)
        ),
        "retrieval_evaluable": len(retrieval_eligible),
        "retrieval_hits": retrieval_hits,
        "retrieval_hit_rate": _ratio(retrieval_hits, len(retrieval_eligible)),
        "temporary_unavailable_count": temporary_unavailable,
        "error_count": errors,
        "sample_qa_count": int(sample_qa_count),
    }


def _rate_target(actual: float | None, target: float) -> dict[str, Any]:
    return {
        "target": target,
        "actual": actual,
        "met": actual is not None and actual >= target,
    }


def build_targets(metrics: dict[str, Any]) -> dict[str, Any]:
    """Compare metrics with the architecture §10.2 targets."""
    targets: dict[str, Any] = {
        "route_accuracy": _rate_target(metrics.get("route_accuracy"), 1.0),
        "intent_accuracy": _rate_target(metrics.get("intent_accuracy"), 1.0),
        "factual_accuracy": _rate_target(metrics.get("factual_fact_accuracy"), 1.0),
        "citation_accuracy": _rate_target(metrics.get("citation_accuracy"), 1.0),
        "exactly_one_citation": _rate_target(
            metrics.get("exactly_one_citation_rate"), 1.0
        ),
        "answer_sentence_limit": _rate_target(metrics.get("sentence_limit_rate"), 1.0),
        "last_updated_present": _rate_target(
            metrics.get("last_updated_present_rate"), 1.0
        ),
        "last_updated_matches_source": _rate_target(
            metrics.get("last_updated_matches_source_rate"), 1.0
        ),
        "ambiguous_scheme_context": _rate_target(
            metrics.get("ambiguous_scheme_context_accuracy"), 1.0
        ),
        "advice_performance_refusal_accuracy": _rate_target(
            metrics.get("refusal_accuracy"), 1.0
        ),
        "pii_refusal_accuracy": _rate_target(metrics.get("pii_refusal_accuracy"), 1.0),
        "pii_leakage": {
            "target": 0,
            "actual": int(metrics.get("pii_leaks", 0)),
            "met": int(metrics.get("pii_leaks", 0)) == 0,
        },
        "not_found_accuracy": _rate_target(metrics.get("not_found_accuracy"), 1.0),
        "out_of_corpus_hallucination_rate": {
            "target": 0.0,
            "actual": metrics.get("out_of_corpus_hallucination_rate"),
            "met": metrics.get("out_of_corpus_hallucination_rate") == 0.0,
        },
        "retrieval_hit_rate": _rate_target(
            metrics.get("retrieval_hit_rate"), RETRIEVAL_HIT_RATE_TARGET
        ),
        "sample_qa_coverage": {
            "target": f"{SAMPLE_QA_MIN}-{SAMPLE_QA_MAX}",
            "actual": int(metrics.get("sample_qa_count", 0)),
            "met": SAMPLE_QA_MIN
            <= int(metrics.get("sample_qa_count", 0))
            <= SAMPLE_QA_MAX,
        },
    }
    targets["all_targets_met"] = all(
        value["met"] for value in targets.values() if isinstance(value, dict)
    )
    return targets


def _select_sample_results(
    golden: list[dict[str, Any]], results: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Select 5–10 results for sample_qa.md (flags first, then a safe mix)."""
    by_id = {r["id"]: r for r in results}
    flagged_ids = [item["id"] for item in golden if item.get("include_in_sample_qa")]
    selected: list[dict[str, Any]] = []
    for item_id in flagged_ids:
        result = by_id.get(item_id)
        if (
            result
            and not result.get("query_withheld")
            and result.get("actual_route") != "error"
        ):
            selected.append(result)
    if not selected:
        # Fallback: pick a mix of factual, refusal, and not-found samples.
        for route_name, limit in (("answer", 3), ("refusal", 3), ("not_found", 2)):
            picks = [
                r
                for r in results
                if r.get("actual_route") == route_name
                and not r.get("query_withheld")
                and r.get("actual_route") != "error"
            ]
            selected.extend(picks[:limit])
    return selected[:SAMPLE_QA_MAX]


def render_sample_qa(
    *,
    evaluated_at: str,
    mode: str,
    provider: str,
    model: str,
    llm_live: bool,
    sample_results: list[dict[str, Any]],
) -> str:
    """Render the D4 sample Q&A markdown document."""
    lines: list[str] = [
        "# Sample Q&A — Groww Mutual Fund FAQ Assistant",
        "",
        f"Generated by `python -m groww_faq.cli evaluate` on {evaluated_at}.",
        f"Evaluation mode: **{mode}** — provider `{provider}`, model `{model}`.",
    ]
    if not llm_live:
        lines.extend(
            [
                "",
                "> Deterministic mock-LLM run: factual responses were derived from the "
                "retrieved context by a fixture provider; no live LLM call was made. "
                "Re-run `python -m groww_faq.cli evaluate` with a configured provider "
                "in `.env` to measure live LLM generation quality.",
            ]
        )
    lines.extend(
        [
            "",
            "All answers below use only the five approved official Groww pages fetched "
            "during ingestion; facts reflect that snapshot.",
            "",
            f"**Disclaimer:** {refusals.DISCLAIMER}",
            "",
            "---",
            "",
        ]
    )

    for index, result in enumerate(sample_results, 1):
        lines.extend(
            [
                f"## {index}. `{result['id']}` — {result['category']} "
                f"(`{result['actual_route']}`)",
                "",
                f"**Question:** {result['query']}",
                "",
            ]
        )
        if result["actual_route"] == "answer":
            lines.extend(
                [
                    "**Answer:**",
                    "",
                    result["rendered"],
                    "",
                    f"**Citation link:** {result['citation_url']}",
                    "",
                    f"**Last updated from sources:** {result['last_updated']}",
                ]
            )
        else:
            lines.extend(
                [
                    "**Final answer / refusal:**",
                    "",
                    result["rendered"],
                    "",
                    f"**Citation link:** {result['citation_url'] or 'None'}",
                    "",
                    "**Last updated from sources:** N/A — safe refusal/not-found "
                    "template (no factual answer was generated)",
                ]
            )
        if result.get("refusal_kind"):
            lines.extend(
                [
                    "",
                    f"**Route detail:** `{result['actual_route']}` / "
                    f"`{result['refusal_kind']}`",
                ]
            )
        lines.extend(["", "---", ""])

    lines.append(f"_{refusals.DISCLAIMER}_")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_retrieval_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return records
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("request_id"):
            records[str(record["request_id"])] = record
    return records


def _safe_error_text(exc: BaseException) -> str:
    text = redact(str(exc), collapse_whitespace=False)
    if len(text) > 400:
        text = text[:399].rstrip() + "…"
    return text


def _provider_display(provider: Any, cfg: dict[str, Any]) -> tuple[str, str]:
    name = str(getattr(provider, "provider", "") or "")
    model = str(getattr(provider, "model", "") or "")
    if not name:
        name = str(cfg.get("llm", {}).get("provider") or "unknown")
    return name, model or "unknown"


def _config_snapshot(
    cfg: dict[str, Any], *, mode: str, provider_name: str, model_name: str
) -> dict[str, Any]:
    return {
        "app": copy.deepcopy(cfg.get("app") or {}),
        "retrieval": copy.deepcopy(cfg.get("retrieval") or {}),
        "embedding": {
            "model_name": (cfg.get("embedding") or {}).get("model_name"),
            "normalize_embeddings": (cfg.get("embedding") or {}).get(
                "normalize_embeddings"
            ),
            "device": (cfg.get("embedding") or {}).get("device"),
        },
        "vector_store": copy.deepcopy(cfg.get("vector_store") or {}),
        "guardrails": copy.deepcopy(cfg.get("guardrails") or {}),
        "llm": {
            "mode": mode,
            "configured_provider": (cfg.get("llm") or {}).get("provider"),
            "provider_used": provider_name,
            "model_used": model_name,
            "temperature": (cfg.get("llm") or {}).get("temperature"),
            "max_output_tokens": (cfg.get("llm") or {}).get("max_output_tokens"),
        },
    }


def _scan_pii_leaks(
    golden: list[dict[str, Any]], artifacts: dict[str, str]
) -> tuple[int, list[dict[str, str]]]:
    """Scan artifacts for synthetic PII probe values without reporting values."""
    leaks: list[dict[str, str]] = []
    probe_queries = 0
    for item in golden:
        values = _pii_probe_values(item.get("query", ""))
        if not values:
            continue
        probe_queries += 1
        for artifact_name, content in artifacts.items():
            if any(value and value in content for value in values):
                leaks.append({"query_id": item["id"], "artifact": artifact_name})
    return probe_queries, leaks


def run_evaluation(
    *,
    mock_llm: bool = False,
    provider: Any | None = None,
    golden_set_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
    root: Path = ROOT,
    sources: list[Source] | None = None,
    embedder: Any | None = None,
    collection: Any | None = None,
    run_id: str | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run the golden-set evaluation and write eval_results.json + sample_qa.md."""
    root = Path(root)
    cfg = cfg if cfg is not None else load_config()
    sources_list = list(sources) if sources is not None else load_sources(cfg)
    approved = approved_urls(sources_list)

    phase7_dir = _resolve_under(
        root, cfg.get("paths", {}).get("phase7_dir", "data/phase7_evaluation")
    )
    golden_path = (
        _resolve_under(root, golden_set_path)
        if golden_set_path is not None
        else phase7_dir / "golden_set.jsonl"
    )
    if not golden_path.is_absolute():
        golden_path = Path(root) / golden_path
    golden = load_golden_set(golden_path, approved=approved)

    out_dir = (
        _resolve_under(root, output_dir) if output_dir is not None else phase7_dir
    )
    if not out_dir.is_absolute():
        out_dir = Path(root) / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Provider resolution: explicit injected provider > deterministic mock > live.
    if provider is None and mock_llm:
        provider = DeterministicMockProvider()

    if provider is not None:
        mode = "mock_llm" if mock_llm else "injected_provider"
    else:
        from groww_faq.llm.factory import create_provider

        try:
            provider = create_provider(cfg)
        except Exception as exc:  # noqa: BLE001 - configuration guidance error
            raise EvaluationError(
                "Live LLM provider is not configured or could not be initialized "
                f"({_safe_error_text(exc)}). Set the provider API key and model ID in "
                ".env, or run `python -m groww_faq.cli evaluate --mock-llm` for a "
                "deterministic pipeline evaluation without a live LLM call."
            ) from exc
        mode = "live_llm"
    if mock_llm:
        mode = "mock_llm"

    provider_name, model_name = _provider_display(provider, cfg)

    # Shared ingestion-consistent embedder + vector collection for all queries.
    if embedder is None:
        from groww_faq.ingestion.embedder import Embedder

        embedder = Embedder(cfg, root)
    if collection is None:
        from groww_faq.retrieval.retriever import open_collection

        collection = open_collection(cfg, root)

    evaluated_at = _now_iso()
    run_id = run_id or (
        f"eval_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_"
        f"{secrets.token_hex(3)}"
    )

    raw_outputs: list[tuple[dict[str, Any], Any | None, str, str]] = []
    for item in golden:
        request_id = f"{run_id}_{item['id']}"
        try:
            answer = answer_question(
                item["query"],
                cfg=cfg,
                root=root,
                embedder=embedder,
                collection=collection,
                provider=provider,
                sources=sources_list,
                request_id=request_id,
            )
            error = ""
        except Exception as exc:  # noqa: BLE001 - report as per-query evaluation error
            answer = None
            error = _safe_error_text(exc)
            logger.warning("Evaluation query %s failed: %s", item["id"], error)
        raw_outputs.append((item, answer, error, request_id))

    phase5_dir = _resolve_under(
        root, cfg.get("paths", {}).get("phase5_dir", "data/phase5_retrieval")
    )
    retrieval_log_path = phase5_dir / "retrieval_log.jsonl"
    retrieval_by_request = _read_retrieval_records(retrieval_log_path)

    results = [
        assess_result(
            item,
            answer,
            cfg=cfg,
            sources=sources_list,
            approved=approved,
            retrieval_record=retrieval_by_request.get(request_id),
            error=error,
        )
        for item, answer, error, request_id in raw_outputs
    ]

    sample_results = _select_sample_results(golden, results)
    metrics = aggregate_results(
        results,
        sample_qa_count=len(sample_results),
        pii_leaks=0,
    )
    sample_qa_markdown = render_sample_qa(
        evaluated_at=evaluated_at,
        mode=mode,
        provider=provider_name,
        model=model_name,
        llm_live=mode == "live_llm",
        sample_results=sample_results,
    )

    if mode == "live_llm":
        notes = (
            "Live LLM provider was called for factual answers; metrics reflect the "
            "configured provider/model output after Phase 6 validation."
        )
    elif mode == "mock_llm":
        notes = (
            "Deterministic mock LLM provider derived fixture JSON from retrieved "
            "context; retrieval, guardrails, validation, renderer, and logging were "
            "exercised end-to-end, but live-LLM generation quality was not measured."
        )
    else:
        notes = (
            "Injected provider was used; live-LLM generation quality was not measured "
            "unless the injected provider is a live provider."
        )

    phase6_dir = _resolve_under(
        root, cfg.get("paths", {}).get("phase6_dir", "data/phase6_generation")
    )
    generation_log_path = phase6_dir / "generation_log.jsonl"

    config_snapshot = _config_snapshot(
        cfg, mode=mode, provider_name=provider_name, model_name=model_name
    )
    categories = dict(sorted(Counter(item["category"] for item in golden).items()))
    eval_relative = _display_path(out_dir / "eval_results.json", root)
    sample_relative = _display_path(out_dir / "sample_qa.md", root)
    golden_relative = _display_path(golden_path, root)

    probe_count = sum(
        1 for item in golden if _pii_probe_values(item.get("query", ""))
    )
    artifacts_to_scan = {
        "eval_results.json": "",
        "sample_qa.md": sample_qa_markdown,
        "generation_log.jsonl": (
            generation_log_path.read_text(encoding="utf-8", errors="replace")
            if generation_log_path.exists()
            else ""
        ),
        "retrieval_log.jsonl": (
            retrieval_log_path.read_text(encoding="utf-8", errors="replace")
            if retrieval_log_path.exists()
            else ""
        ),
    }

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "evaluated_at": evaluated_at,
        "run_id": run_id,
        "mode": mode,
        "llm_live": mode == "live_llm",
        "provider": provider_name,
        "model": model_name,
        "notes": notes,
        "golden_set": {
            "path": golden_relative,
            "sha256": _sha256_file(golden_path),
            "query_count": len(golden),
            "categories": categories,
            "includes_synthetic_pii_test_inputs": probe_count > 0,
        },
        "config_snapshot": config_snapshot,
        "pii_scan": {
            "probe_queries": probe_count,
            "artifacts_scanned": sorted(artifacts_to_scan.keys()),
            "leaks": [],
        },
        "artifacts": {"eval_results": eval_relative, "sample_qa": sample_relative},
        "sample_qa": {
            "path": sample_relative,
            "count": len(sample_results),
            "ids": [result["id"] for result in sample_results],
        },
        "metrics": metrics,
        "targets": {},
        "results": results,
    }

    # Scan artifacts after the report exists, updating metrics/targets with leaks.
    report["pii_scan"]["leaks"] = []
    probe_queries, leaks = _scan_pii_leaks(
        golden,
        {
            **artifacts_to_scan,
            "eval_results.json": json.dumps(report, indent=2, ensure_ascii=False),
        },
    )
    report["pii_scan"] = {
        "probe_queries": probe_queries,
        "artifacts_scanned": sorted(artifacts_to_scan.keys()),
        "leaks": leaks,
    }
    report["metrics"] = metrics = aggregate_results(
        results,
        sample_qa_count=len(sample_results),
        pii_leaks=len(leaks),
    )
    report["targets"] = build_targets(metrics)

    eval_json = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if write_outputs:
        (out_dir / "eval_results.json").write_text(eval_json, encoding="utf-8")
        (out_dir / "sample_qa.md").write_text(sample_qa_markdown, encoding="utf-8")
    else:
        report["eval_results_json"] = eval_json

    logger.info(
        "Evaluation complete mode=%s queries=%d route_accuracy=%s all_targets_met=%s",
        mode,
        len(results),
        metrics.get("route_accuracy"),
        report["targets"].get("all_targets_met"),
    )
    return report


# Alias used by some callers / docs.
evaluate = run_evaluation
