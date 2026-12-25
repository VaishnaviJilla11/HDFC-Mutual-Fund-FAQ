"""Small, deterministic FAQ path for serverless deployments.

The full local app uses embeddings and Chroma. This compact path uses only
persisted fact chunks, shared intent/PII guardrails, and exact fact labels so a
serverless build does not need to download a model or ship a local vector DB.
It fails closed when the query cannot be tied to one fact chunk.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from groww_faq.config import ROOT, load_config, load_sources
from groww_faq.generation.service import Answer
from groww_faq.guardrails import refusals
from groww_faq.guardrails.intent import classify
from groww_faq.guardrails.pii import check_pii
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

    best_url = refusals.amc_overview_url(sources)
    available = chunks if chunks is not None else load_chunks(root)
    if hints.unmapped_fact_hints or not hints.preferred_fact_labels:
        body = refusals.not_found_body(best_url)
        return Answer(route="not_found", body=body, rendered=body, citation_url=best_url, intent=intent)

    candidates = [
        item
        for item in available
        if item.get("fact_label") in hints.preferred_fact_labels
        and item.get("source_url") in allowed
    ]
    if hints.scheme_name:
        candidates = [item for item in candidates if item.get("scheme_name") == hints.scheme_name]
    if not candidates:
        body = refusals.not_found_body(best_url)
        return Answer(route="not_found", body=body, rendered=body, citation_url=best_url, intent=intent)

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
