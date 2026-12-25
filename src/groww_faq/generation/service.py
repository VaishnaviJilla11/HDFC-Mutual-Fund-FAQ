"""Phase 6 — Guarded LLM generation orchestration.

``answer_question`` applies input guardrails (PII + intent) **before** any
retrieval or LLM call, retrieves grounded chunks with Phase 5, enforces the
retrieval confidence gate, calls the configured provider with a constrained
grounding prompt, validates/repairs the structured output, renders the answer
deterministically, and appends one record to
``data/phase6_generation/generation_log.jsonl``.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from groww_faq.config import ROOT, Source, approved_urls, load_config, load_sources
from groww_faq.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from groww_faq.guardrails import refusals
from groww_faq.guardrails.intent import classify
from groww_faq.guardrails.pii import check_pii, redact
from groww_faq.guardrails.validators import (
    ValidationResult,
    parse_json,
    validate_answer,
)
from groww_faq.logging_utils import get_logger

logger = get_logger(__name__)

# Routes returned on Answer:
#   answer     — validated, grounded factual answer with one citation
#   refusal    — advice/performance/out-of-scope or temporary unavailability
#   not_found  — low-confidence gate or ungroundable/invalid model output
#   pii_refusal— personal identifiers detected before any logging/retrieval/LLM


@dataclass
class Answer:
    """Structured answer returned by :func:`answer_question`."""

    route: str
    body: str
    rendered: str
    citation_url: str = ""
    last_updated: str = ""
    intent: str = ""
    refusal_kind: str = ""
    request_id: str = ""
    provider: str = ""
    model: str = ""
    latency_ms: int = 0
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    validation: Any = None

    @property
    def answer(self) -> str:
        """Alias for the answer/refusal body text."""
        return self.body

    @property
    def text(self) -> str:
        """Alias for the full rendered answer text."""
        return self.rendered


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _new_request_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"req_{stamp}_{secrets.token_hex(3)}"


def _resolve_under(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def _append_log(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _configured_llm_meta(cfg: dict[str, Any]) -> tuple[str, str]:
    """Best-effort configured provider/model names without requiring secrets."""
    llm_cfg = cfg.get("llm") or {}
    providers = llm_cfg.get("providers") or {}
    active = str(os.getenv("LLM_PROVIDER") or llm_cfg.get("provider") or "").strip()
    names = providers.get(active) if isinstance(providers, dict) else None
    model = ""
    if isinstance(names, dict):
        model_env = str(names.get("model_env_var") or "").strip()
        if model_env:
            model = os.getenv(model_env, "").strip()
    return active, model


def _safe_error(exc: BaseException, provider_obj: Any = None) -> str:
    """Sanitize an exception string before logging (never leak keys/PII)."""
    text = str(exc)
    secret = getattr(provider_obj, "api_key", None) if provider_obj is not None else None
    if isinstance(secret, str) and secret:
        text = text.replace(secret, "[REDACTED_KEY]")
    # Defensive masking for common key shapes even in third-party messages.
    text = re.sub(
        r"\b(?:gsk_|sk-|AIza)[A-Za-z0-9_\-]{6,}", "[REDACTED_KEY]", text
    )
    text = redact(text)
    if len(text) > 400:
        text = text[:399].rstrip() + "…"
    return text


def _safe_raw_text(text: Any) -> str:
    """Sanitize raw model output before it is persisted to the log."""
    value = "" if text is None else str(text)
    value = redact(value, collapse_whitespace=False)
    if len(value) > 4000:
        value = value[:3997] + "…"
    return value


def _render_factual(body: str, citation_url: str, last_updated: str) -> str:
    return (
        f"{body} [Source]({citation_url})\n\n"
        f"Last updated from sources: {last_updated}"
    )


def _result_fields(
    result: Any, default_provider: str, default_model: str
) -> tuple[str, str, str, int, dict[str, Any] | None]:
    """Normalize a provider result (LLMResult or simple test double)."""
    if isinstance(result, str):
        return result, default_provider, default_model, 0, None
    if isinstance(result, dict):
        text = str(result.get("text") or "")
        provider_name = result.get("provider") or default_provider
        model = result.get("model") or default_model
        latency = int(result.get("latency_ms") or 0)
        usage = result.get("usage")
        return text, str(provider_name), str(model), latency, (
            usage if isinstance(usage, dict) else None
        )
    text = "" if getattr(result, "text", None) is None else str(result.text)
    provider_name = getattr(result, "provider", None) or default_provider
    model = getattr(result, "model", None) or default_model
    latency = int(getattr(result, "latency_ms", 0) or 0)
    usage = getattr(result, "usage", None)
    return text, str(provider_name), str(model), latency, (
        usage if isinstance(usage, dict) else None
    )


def _call_provider(
    provider_obj: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float,
    max_output_tokens: int,
) -> tuple[Any | None, str | None, int]:
    """Call the provider with one retry on exception.

    Returns ``(result, sanitized_error, attempts)``. Never raises for provider
    call failures; callers map the failure to the temporary-unavailable template.
    """
    last_error: str | None = None
    attempts = 0
    for _ in range(2):
        attempts += 1
        try:
            result = provider_obj.generate(
                system_prompt,
                user_prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            return result, None, attempts
        except Exception as exc:  # noqa: BLE001 - provider failures are handled
            last_error = _safe_error(exc, provider_obj)
            logger.warning(
                "LLM provider call failed (attempt %d/2): %s",
                attempts,
                last_error,
            )
    return None, last_error or "LLM provider call failed", attempts


def _parse_and_validate(
    raw_text: str,
    selected: list[Any],
    approved: set[str],
    *,
    max_sentences: int,
) -> tuple[dict[str, Any] | None, ValidationResult]:
    try:
        parsed = parse_json(raw_text)
    except ValueError as exc:
        return None, ValidationResult(
            valid=False,
            checks={"json_valid": False},
            errors=[str(exc)],
        )
    validation = validate_answer(
        parsed, selected, approved, max_sentences=max_sentences
    )
    return parsed, validation


def _validation_log(validation: Any) -> dict[str, Any] | None:
    if validation is None:
        return None
    if hasattr(validation, "to_dict"):
        return validation.to_dict()
    if isinstance(validation, dict):
        return validation
    return {"valid": bool(getattr(validation, "valid", False))}


def answer_question(
    question: str,
    *,
    cfg: dict[str, Any] | None = None,
    root: Path = ROOT,
    embedder: Any = None,
    collection: Any = None,
    provider: Any = None,
    sources: list[Source] | None = None,
    request_id: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
) -> Answer:
    """Answer one user question through the Phase 6 guarded RAG pipeline."""
    started = time.perf_counter()
    cfg = cfg if cfg is not None else load_config()
    root = Path(root)
    source_list = list(sources) if sources is not None else load_sources(cfg)
    approved = approved_urls(source_list)
    request_id = request_id or _new_request_id()

    raw_question = "" if question is None else str(question)

    llm_cfg = cfg.get("llm") or {}
    active_provider, configured_model = _configured_llm_meta(cfg)
    temp = float(
        temperature if temperature is not None else llm_cfg.get("temperature", 0.0)
    )
    max_tokens = int(
        max_output_tokens
        if max_output_tokens is not None
        else llm_cfg.get("max_output_tokens", 220)
    )
    max_sentences = int((cfg.get("app") or {}).get("answer_max_sentences", 3))

    phase6_dir = _resolve_under(
        root, cfg.get("paths", {}).get("phase6_dir", "data/phase6_generation")
    )
    log_path = phase6_dir / "generation_log.jsonl"

    def elapsed_ms() -> int:
        return int((time.perf_counter() - started) * 1000)

    def log_record(record: dict[str, Any]) -> None:
        try:
            _append_log(log_path, record)
        except OSError as exc:  # pragma: no cover - filesystem failure
            logger.warning("Could not append generation log: %s", _safe_error(exc))

    # 1. PII guard — before any logging of query content, retrieval, or LLM.
    pii_check = check_pii(raw_question)
    if pii_check.detected:
        log_record(
            {
                "request_id": request_id,
                "timestamp": _now_iso(),
                "route": "pii_refusal",
                "pii_types": list(pii_check.pii_types),
            }
        )
        body = refusals.pii_body()
        return Answer(
            route="pii_refusal",
            body=body,
            rendered=body,
            intent="pii",
            refusal_kind="pii",
            request_id=request_id,
            provider=active_provider,
            model=configured_model,
            latency_ms=elapsed_ms(),
        )

    # 2. Defensive sanitization + deterministic intent routing (no LLM).
    sanitized_query = redact(raw_question)
    query_preview = _sanitize_preview(sanitized_query)
    intent = classify(sanitized_query, source_list)

    if intent != "factual":
        if intent == "performance":
            link = refusals.factsheet_link(cfg, source_list, sanitized_query)
            body = refusals.performance_body(link)
            refusal_kind = "performance"
        elif intent == "opinion_or_portfolio":
            link = refusals.education_link(cfg, source_list)
            body = refusals.opinion_body(link)
            refusal_kind = "opinion_or_portfolio"
        else:
            link = ""
            body = refusals.out_of_scope_body()
            refusal_kind = "out_of_scope"
            intent = "out_of_scope" if intent == "out_of_scope" else intent
        rendered = body
        latency = elapsed_ms()
        log_record(
            {
                "request_id": request_id,
                "timestamp": _now_iso(),
                "provider": active_provider,
                "model": configured_model,
                "temperature": temp,
                "query_preview": query_preview,
                "intent": intent,
                "retrieved_chunk_ids": [],
                "raw_llm_text": None,
                "parsed": None,
                "validation": {
                    "valid": True,
                    "checks": {"intent_guardrail": True},
                    "errors": [],
                },
                "final_route": "refusal",
                "refusal_kind": refusal_kind,
                "final_rendered": rendered,
                "latency_ms": latency,
            }
        )
        return Answer(
            route="refusal",
            body=body,
            rendered=rendered,
            citation_url=link,
            intent=intent,
            refusal_kind=refusal_kind,
            request_id=request_id,
            provider=active_provider,
            model=configured_model,
            latency_ms=latency,
        )

    # 3. Factual retrieval (Phase 5) with lazy embedder/collection setup.
    if embedder is None:
        from groww_faq.ingestion.embedder import Embedder

        embedder = Embedder(cfg, root)
    if collection is None:
        from groww_faq.retrieval.retriever import open_collection

        collection = open_collection(cfg, root)
    from groww_faq.retrieval.retriever import retrieve

    retrieval = retrieve(
        sanitized_query,
        cfg=cfg,
        root=root,
        embedder=embedder,
        collection=collection,
        request_id=request_id,
        intent=intent,
        sources=source_list,
    )
    selected = list(retrieval.selected)
    retrieved_ids = [match.chunk_id for match in selected]
    candidate_ids = [match.chunk_id for match in retrieval.matches]
    best_url = refusals.best_match_url(selected or retrieval.matches, source_list, cfg)

    # 4. Retrieval confidence gate — no LLM call when nothing passes.
    if not retrieval.gate_passed or not selected:
        body = refusals.not_found_body(best_url)
        rendered = body
        latency = elapsed_ms()
        validation_log = {
            "valid": True,
            "checks": {"retrieval_gate_passed": False},
            "errors": ["Retrieval confidence gate failed; no LLM call made."],
        }
        log_record(
            {
                "request_id": request_id,
                "timestamp": _now_iso(),
                "provider": active_provider,
                "model": configured_model,
                "temperature": temp,
                "query_preview": query_preview,
                "intent": intent,
                "retrieved_chunk_ids": retrieved_ids,
                "candidate_chunk_ids": candidate_ids,
                "raw_llm_text": None,
                "parsed": None,
                "validation": validation_log,
                "final_route": "not_found",
                "refusal_kind": "retrieval_gate",
                "final_rendered": rendered,
                "latency_ms": latency,
            }
        )
        return Answer(
            route="not_found",
            body=body,
            rendered=rendered,
            citation_url=best_url,
            intent=intent,
            refusal_kind="retrieval_gate",
            request_id=request_id,
            provider=active_provider,
            model=configured_model,
            latency_ms=latency,
            retrieved_chunk_ids=retrieved_ids,
            validation=ValidationResult(
                valid=True,
                checks={"retrieval_gate_passed": False},
                errors=list(validation_log["errors"]),
            ),
        )

    # Scheme-less fact queries: ground deterministically in the top exact fact-hint
    # chunk instead of allowing the model to choose an unsupported route.
    preferred_labels = set(retrieval.hints.preferred_fact_labels)
    top_match = selected[0] if selected else None

    # Multi-scheme manager questions need all matching manager chunks, not one
    # top result. Keep single-scheme answers on the exact-fact path below.
    manager_query = "fund_manager" in preferred_labels
    lower_question = sanitized_query.lower()
    plural_manager_query = manager_query and any(
        term in lower_question
        for term in ("who are", "fund managers", "all schemes", "all funds", "multiple", "listed schemes")
    )
    if plural_manager_query:
        manager_chunks: list[Any] = []
        chunks_path = root / cfg["paths"].get("phase2_dir", "data/phase2_chunking") / "chunks.jsonl"
        if chunks_path.exists():
            try:
                for line in chunks_path.read_text(encoding="utf-8").splitlines():
                    chunk = json.loads(line)
                    if chunk.get("fact_label") == "fund_manager":
                        manager_chunks.append(chunk)
            except (OSError, json.JSONDecodeError):
                manager_chunks = []
        if not manager_chunks:
            manager_chunks = [match for match in selected if match.fact_label == "fund_manager"]

        if manager_chunks:
            manager_chunks = sorted(manager_chunks, key=lambda chunk: (
                str(chunk["scheme_name"] if isinstance(chunk, dict) else chunk.scheme_name)
            ))
            parts = []
            for chunk in manager_chunks:
                if isinstance(chunk, dict):
                    scheme_name = str(chunk["scheme_name"])
                    manager_text = str(chunk["text"])
                    source_url = str(chunk["source_url"])
                    fetched_at = str(chunk["fetched_at"])
                    chunk_id = str(chunk["chunk_id"])
                else:
                    scheme_name = chunk.scheme_name
                    manager_text = chunk.text
                    source_url = chunk.source_url
                    fetched_at = chunk.fetched_at
                    chunk_id = chunk.chunk_id
                manager_name = manager_text.rsplit(":", 1)[-1].strip().rstrip(".")
                parts.append(
                    f"{scheme_name} — {manager_name}"
                    f" ([Source]({source_url}))"
                )
            body = "Fund managers: " + "; ".join(parts) + "."
            first_url = str(manager_chunks[0]["source_url"] if isinstance(manager_chunks[0], dict) else manager_chunks[0].source_url)
            updated_dates = sorted({
                str(chunk["fetched_at"][:10] if isinstance(chunk, dict) else chunk.fetched_at[:10])
                for chunk in manager_chunks
            })
            last_updated = updated_dates[-1] if len(updated_dates) == 1 else ""
            rendered = body
            if last_updated:
                rendered += f"\n\nLast updated from sources: {last_updated}"
            manager_ids = [
                str(chunk["chunk_id"] if isinstance(chunk, dict) else chunk.chunk_id)
                for chunk in manager_chunks
            ]
            latency = elapsed_ms()
            validation = ValidationResult(
                valid=True,
                checks={"retrieval_gate_passed": True, "multi_manager_grounding": True},
                errors=[],
                sanitized_answer=body,
                citation_url=first_url,
                last_updated=last_updated,
                sentence_count=1,
            )
            log_record(
                {
                    "request_id": request_id,
                    "timestamp": _now_iso(),
                    "provider": active_provider,
                    "model": configured_model,
                    "temperature": temp,
                    "query_preview": query_preview,
                    "intent": intent,
                    "retrieved_chunk_ids": manager_ids,
                    "candidate_chunk_ids": candidate_ids,
                    "raw_llm_text": None,
                    "parsed": None,
                    "validation": _validation_log(validation),
                    "final_route": "answer",
                    "refusal_kind": "",
                    "final_rendered": rendered,
                    "citation_url": first_url,
                    "last_updated": last_updated,
                    "latency_ms": latency,
                    "provider_latency_ms": 0,
                    "provider_attempts": 0,
                    "usage": None,
                }
            )
            return Answer(
                route="answer",
                body=body,
                rendered=rendered,
                citation_url=first_url,
                last_updated=last_updated,
                intent=intent,
                refusal_kind="",
                request_id=request_id,
                provider=active_provider,
                model=configured_model,
                latency_ms=latency,
                retrieved_chunk_ids=manager_ids,
                validation=validation,
            )
    if (
        top_match is not None
        and top_match.fact_label in preferred_labels
    ):
        body = top_match.text
        citation_url = top_match.source_url
        last_updated = top_match.fetched_at[:10]
        rendered = _render_factual(body, citation_url, last_updated)
        latency = elapsed_ms()
        validation = ValidationResult(
            valid=True,
            checks={
                "retrieval_gate_passed": True,
                "deterministic_ambiguous_fact": True,
                "citation_approved": citation_url in approved,
            },
            errors=[],
            sanitized_answer=body,
            citation_url=citation_url,
            last_updated=last_updated,
            sentence_count=1,
        )
        log_record(
            {
                "request_id": request_id,
                "timestamp": _now_iso(),
                "provider": active_provider,
                "model": configured_model,
                "temperature": temp,
                "query_preview": query_preview,
                "intent": intent,
                "retrieved_chunk_ids": retrieved_ids,
                "candidate_chunk_ids": candidate_ids,
                "raw_llm_text": None,
                "parsed": None,
                "validation": _validation_log(validation),
                "final_route": "answer",
                "refusal_kind": "",
                "final_rendered": rendered,
                "citation_url": citation_url,
                "last_updated": last_updated,
                "latency_ms": latency,
                "provider_latency_ms": 0,
                "provider_attempts": 0,
                "usage": None,
            }
        )
        logger.info(
            "Answered ambiguous scheme fact request_id=%s from top grounded chunk",
            request_id,
        )
        return Answer(
            route="answer",
            body=body,
            rendered=rendered,
            citation_url=citation_url,
            last_updated=last_updated,
            intent=intent,
            refusal_kind="",
            request_id=request_id,
            provider=active_provider,
            model=configured_model,
            latency_ms=latency,
            retrieved_chunk_ids=retrieved_ids,
            validation=validation,
        )

    # 5. Provider creation (lazy) — failure degrades to temporary-unavailable.
    provider_obj = provider
    creation_error: str | None = None
    if provider_obj is None:
        try:
            from groww_faq.llm.factory import create_provider

            provider_obj = create_provider(cfg)
        except Exception as exc:  # noqa: BLE001 - config/SDK/key errors handled safely
            creation_error = _safe_error(exc)

    def temporary_unavailable(
        error_text: str,
        *,
        raw_text: str | None = None,
        parsed: dict[str, Any] | None = None,
        validation: Any = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        attempts: int | None = None,
        usage: dict[str, Any] | None = None,
    ) -> Answer:
        body = refusals.temporary_unavailable_body(best_url)
        rendered = body
        latency = elapsed_ms()
        validation_log = (
            _validation_log(validation)
            if validation is not None
            else {"valid": False, "checks": {"provider_call": False}, "errors": [error_text]}
        )
        record: dict[str, Any] = {
            "request_id": request_id,
            "timestamp": _now_iso(),
            "provider": provider_name or active_provider,
            "model": model_name or configured_model,
            "temperature": temp,
            "query_preview": query_preview,
            "intent": intent,
            "retrieved_chunk_ids": retrieved_ids,
            "candidate_chunk_ids": candidate_ids,
            "raw_llm_text": _safe_raw_text(raw_text) if raw_text is not None else None,
            "parsed": parsed,
            "validation": validation_log,
            "final_route": "refusal",
            "refusal_kind": "temporary_unavailable",
            "final_rendered": rendered,
            "latency_ms": latency,
            "error": error_text,
        }
        if attempts is not None:
            record["provider_attempts"] = attempts
        if usage is not None:
            record["usage"] = usage
        log_record(record)
        return Answer(
            route="refusal",
            body=body,
            rendered=rendered,
            citation_url=best_url,
            intent=intent,
            refusal_kind="temporary_unavailable",
            request_id=request_id,
            provider=provider_name or active_provider,
            model=model_name or configured_model,
            latency_ms=latency,
            retrieved_chunk_ids=retrieved_ids,
            validation=validation,
        )

    if provider_obj is None:
        return temporary_unavailable(
            creation_error or "LLM provider could not be initialized."
        )

    # 6. Grounded prompt + provider call (one retry on exception).
    prompt = build_user_prompt(sanitized_query, selected)
    raw_result, call_error, attempts = _call_provider(
        provider_obj,
        SYSTEM_PROMPT,
        prompt,
        temperature=temp,
        max_output_tokens=max_tokens,
    )
    if call_error is not None or raw_result is None:
        return temporary_unavailable(
            call_error or "LLM provider call failed.", attempts=attempts
        )

    raw_text, provider_name, model_name, provider_latency, usage = _result_fields(
        raw_result, active_provider, configured_model
    )
    total_attempts = attempts
    parsed, validation = _parse_and_validate(
        raw_text, selected, approved, max_sentences=max_sentences
    )

    # 7. One repair retry with validator feedback when output is invalid.
    if not validation.valid:
        feedback = list(validation.errors) or [
            "Return ONLY valid JSON matching the required schema."
        ]
        repair_prompt = build_user_prompt(
            sanitized_query, selected, feedback=feedback
        )
        repair_result, repair_error, repair_attempts = _call_provider(
            provider_obj,
            SYSTEM_PROMPT,
            repair_prompt,
            temperature=temp,
            max_output_tokens=max_tokens,
        )
        total_attempts += repair_attempts
        if repair_error is not None or repair_result is None:
            return temporary_unavailable(
                repair_error or "LLM provider repair call failed.",
                raw_text=raw_text,
                parsed=parsed,
                validation=validation,
                provider_name=provider_name,
                model_name=model_name,
                attempts=total_attempts,
                usage=usage,
            )
        raw_text, provider_name, model_name, provider_latency, usage = (
            _result_fields(repair_result, active_provider, configured_model)
        )
        parsed, validation = _parse_and_validate(
            raw_text, selected, approved, max_sentences=max_sentences
        )

    def log_generation(
        final_route: str,
        final_rendered: str,
        *,
        refusal_kind: str = "",
        citation_url: str = "",
        last_updated: str = "",
    ) -> None:
        log_record(
            {
                "request_id": request_id,
                "timestamp": _now_iso(),
                "provider": provider_name,
                "model": model_name,
                "temperature": temp,
                "query_preview": query_preview,
                "intent": intent,
                "retrieved_chunk_ids": retrieved_ids,
                "candidate_chunk_ids": candidate_ids,
                "raw_llm_text": _safe_raw_text(raw_text),
                "parsed": parsed,
                "validation": _validation_log(validation),
                "final_route": final_route,
                "refusal_kind": refusal_kind,
                "final_rendered": final_rendered,
                "citation_url": citation_url,
                "last_updated": last_updated,
                "latency_ms": elapsed_ms(),
                "provider_latency_ms": provider_latency,
                "provider_attempts": total_attempts,
                "usage": usage,
            }
        )

    # 8a. Model returned a refusal/not-found route: render deterministic template.
    parsed_route = parsed.get("route") if isinstance(parsed, dict) else None
    if parsed_route in {"not_found", "refusal"}:
        body = refusals.not_found_body(best_url)
        rendered = body
        kind = "llm_not_found" if parsed_route == "not_found" else "llm_refusal"
        log_generation("not_found", rendered, refusal_kind=kind, citation_url=best_url)
        return Answer(
            route="not_found",
            body=body,
            rendered=rendered,
            citation_url=best_url,
            intent=intent,
            refusal_kind=kind,
            request_id=request_id,
            provider=provider_name,
            model=model_name,
            latency_ms=elapsed_ms(),
            retrieved_chunk_ids=retrieved_ids,
            validation=validation,
        )

    # 8b. Invalid after repair -> deterministic not-found fallback.
    if not validation.valid:
        body = refusals.not_found_body(best_url)
        rendered = body
        log_generation(
            "not_found",
            rendered,
            refusal_kind="validation_failed",
            citation_url=best_url,
        )
        return Answer(
            route="not_found",
            body=body,
            rendered=rendered,
            citation_url=best_url,
            intent=intent,
            refusal_kind="validation_failed",
            request_id=request_id,
            provider=provider_name,
            model=model_name,
            latency_ms=elapsed_ms(),
            retrieved_chunk_ids=retrieved_ids,
            validation=validation,
        )

    # 8c. Valid grounded factual answer: render deterministically.
    body = validation.sanitized_answer
    citation_url = validation.citation_url
    last_updated = validation.last_updated
    rendered = _render_factual(body, citation_url, last_updated)
    log_generation(
        "answer",
        rendered,
        citation_url=citation_url,
        last_updated=last_updated,
    )
    logger.info(
        "Answered request_id=%s provider=%s model=%s chunks=%d sentences=%d",
        request_id,
        provider_name,
        model_name,
        len(selected),
        validation.sentence_count,
    )
    return Answer(
        route="answer",
        body=body,
        rendered=rendered,
        citation_url=citation_url,
        last_updated=last_updated,
        intent=intent,
        refusal_kind="",
        request_id=request_id,
        provider=provider_name,
        model=model_name,
        latency_ms=elapsed_ms(),
        retrieved_chunk_ids=retrieved_ids,
        validation=validation,
    )


def _sanitize_preview(query: str, max_chars: int = 200) -> str:
    from groww_faq.retrieval.retriever import sanitize_query_preview

    return sanitize_query_preview(query, max_chars=max_chars)
