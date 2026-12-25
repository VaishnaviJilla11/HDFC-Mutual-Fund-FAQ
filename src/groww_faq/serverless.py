"""Compact FAQ path for serverless deployments.

The full local app uses embeddings and Chroma. This compact path uses only
persisted fact chunks, shared intent/PII guardrails, and exact fact labels. Groq
can generate a concise answer from those chunks, while a serverless build avoids
downloading an embedding model or shipping a local vector DB. The path fails
closed when a query cannot be tied to one fact chunk.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from groww_faq.config import ROOT, load_config, load_sources
from groww_faq.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from groww_faq.generation.service import Answer
from groww_faq.guardrails import refusals
from groww_faq.guardrails.intent import classify
from groww_faq.guardrails.pii import check_pii
from groww_faq.guardrails.validators import parse_json, validate_answer
from groww_faq.llm.factory import create_provider
from groww_faq.retrieval.query_analysis import analyze_query


def load_chunks(root: Path = ROOT) -> list[dict[str, Any]]:
    cfg = load_config()
    path = Path(root) / cfg["paths"]["phase2_dir"] / "chunks.jsonl"
    if not path.is_file():
        return []
    chunks: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            if isinstance(item, dict):
                chunks.append(item)
    return chunks


def _split_link(body: str) -> tuple[str, str]:
    """Move a template's one Markdown link into a separately rendered field."""
    match = re.search(r"\[([^\]]+)\]\((https://groww\.in/[^)]+)\)", body)
    if not match:
        return body, ""
    text = body[: match.start()] + match.group(1) + body[match.end() :]
    return re.sub(r"\s+", " ", text).strip(), match.group(2)


def _generate_with_groq(
    question: str,
    chunks: list[dict[str, Any]],
    cfg: dict[str, Any],
    allowed: set[str],
) -> Answer | None:
    """Generate a grounded answer with Groq and validate it against its chunks."""
    try:
        provider = create_provider(cfg, provider="groq")
        prompt = build_user_prompt(question, chunks)
        prompt += (
            "\n\nFor acronym questions, use the expansion only if CONTEXT states it. "
            "Otherwise say that the approved page does not spell out the acronym."
        )
        result = provider.generate(
            SYSTEM_PROMPT,
            prompt,
            temperature=float((cfg.get("llm") or {}).get("temperature", 0.0)),
            max_output_tokens=int((cfg.get("llm") or {}).get("max_output_tokens", 220)),
        )
        parsed = parse_json(result.text)
        validation = validate_answer(parsed, chunks, allowed, max_sentences=3)
    except Exception:
        # Missing credentials, provider errors, and invalid model responses all
        # fall back to the deterministic chunk response below.
        return None

    if not validation.valid or parsed.get("route") != "answer":
        return None
    context_text = " ".join(str(chunk.get("text", "")) for chunk in chunks)
    normalized_context = re.sub(r"\s+", " ", context_text).casefold()
    for acronym in re.findall(r"\b[A-Z]{2,}\b", question):
        expansion_claim = re.search(
            rf"\b{re.escape(acronym)}\b\s+"
            rf"(?:stands\s+for|means|is\s+short\s+for|expands\s+to)\s+([^.!?;]+)",
            validation.sanitized_answer,
            re.I,
        )
        if expansion_claim:
            claimed_expansion = re.sub(
                r"\s+", " ", expansion_claim.group(1)
            ).strip().casefold()
            if claimed_expansion and claimed_expansion not in normalized_context:
                return None
    rendered = (
        f"{validation.sanitized_answer} [Source]({validation.citation_url})\n\n"
        f"Last updated from sources: {validation.last_updated}"
    )
    return Answer(
        route="answer",
        body=validation.sanitized_answer,
        rendered=rendered,
        citation_url=validation.citation_url,
        last_updated=validation.last_updated,
        intent="factual",
        provider="groq",
        model=str(getattr(result, "model", "")),
        latency_ms=int(getattr(result, "latency_ms", 0) or 0),
        retrieved_chunk_ids=[str(chunk.get("chunk_id", "")) for chunk in chunks],
        validation=validation,
    )


def answer_serverless(
    question: str,
    *,
    chunks: list[dict[str, Any]] | None = None,
    root: Path = ROOT,
) -> Answer:
    """Answer using an exact fact-label match and one approved source page."""
    cfg = load_config()
    sources = load_sources(cfg)
    allowed = {source.url for source in sources}
    query = str(question or "").strip()

    if check_pii(query).detected:
        body = refusals.pii_body()
        return Answer(route="pii_refusal", body=body, rendered=body, intent="pii")

    intent = classify(query, sources, pii_detected=False)
    if intent == "performance":
        url = refusals.factsheet_link(cfg, sources, query)
        body = refusals.performance_body(url)
        return Answer(route="refusal", body=body, rendered=body, citation_url=url, intent=intent)
    if intent == "opinion_or_portfolio":
        url = refusals.education_link(cfg, sources)
        body = refusals.opinion_body(url)
        return Answer(route="refusal", body=body, rendered=body, citation_url=url, intent=intent)
    if intent != "factual":
        body = refusals.out_of_scope_body()
        return Answer(route="refusal", body=body, rendered=body, intent="out_of_scope")

    hints = analyze_query(query, sources)
    if len(hints.schemes) > 1:
        body = "Please ask about one scheme at a time so I can cite the page that supports the answer."
        return Answer(
            route="refusal",
            body=body,
            rendered=body,
            intent=intent,
            refusal_kind="multi_scheme_single_citation",
        )

    definition_query = bool(
        hints.scheme_name
        and re.search(r"\b(?:what\s+is|define|meaning\s+of)\b", query, re.I)
    )
    preferred_labels = list(hints.preferred_fact_labels)
    if definition_query and not preferred_labels:
        preferred_labels = ["scheme_type"]

    best_url = refusals.amc_overview_url(sources)
    available = chunks if chunks is not None else load_chunks(root)
    if hints.unmapped_fact_hints or not preferred_labels:
        body = refusals.not_found_body(best_url)
        return Answer(route="not_found", body=body, rendered=body, citation_url=best_url, intent=intent)

    candidates = [
        item
        for item in available
        if item.get("fact_label") in preferred_labels
        and item.get("source_url") in allowed
    ]
    if hints.scheme_name:
        candidates = [item for item in candidates if item.get("scheme_name") == hints.scheme_name]
    if definition_query and candidates:
        # Add only adjacent facts from the same scheme page. This gives Groq
        # useful context while preserving the single-source citation contract.
        source_url = candidates[0].get("source_url")
        scheme_name = candidates[0].get("scheme_name")
        related_labels = {"scheme_type", "category", "lock_in"}
        candidates = [
            item
            for item in available
            if item.get("source_url") == source_url
            and item.get("scheme_name") == scheme_name
            and item.get("fact_label") in related_labels
        ]
    if not candidates:
        body = refusals.not_found_body(best_url)
        return Answer(route="not_found", body=body, rendered=body, citation_url=best_url, intent=intent)

    generated = _generate_with_groq(query, candidates, cfg, allowed)
    if generated is not None:
        return generated

    # A no-scheme query is explicitly answered from one chunk and names its
    # scheme in the stored chunk text. This keeps the single-source contract.
    chunk = candidates[0]
    citation = str(chunk["source_url"])
    updated = str(chunk.get("fetched_at", ""))[:10]
    body = str(chunk.get("text", "")).strip()
    if not body or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", updated):
        body = refusals.not_found_body(citation)
        return Answer(route="not_found", body=body, rendered=body, citation_url=citation, intent=intent)
    rendered = f"{body} [Source]({citation})\n\nLast updated from sources: {updated}"
    return Answer(
        route="answer",
        body=body,
        rendered=rendered,
        citation_url=citation,
        last_updated=updated,
        intent=intent,
        retrieved_chunk_ids=[str(chunk.get("chunk_id", ""))],
    )


def api_payload(question: str, *, chunks: list[dict[str, Any]] | None = None) -> dict[str, str]:
    """Return plain text and structured citation fields for safe UI rendering."""
    answer = answer_serverless(question, chunks=chunks)
    body, embedded_url = _split_link(answer.body)
    citation = answer.citation_url or embedded_url
    if citation not in {source.url for source in load_sources()}:
        citation = ""
    return {
        "route": answer.route,
        "answer": body,
        "citation_url": citation,
        "last_updated": answer.last_updated,
    }
