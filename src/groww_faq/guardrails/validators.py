"""Pre/post-generation validation for Phase 6.

Hard checks applied to the parsed LLM answer before anything is rendered:
valid JSON/route, grounded + approved citation, no LLM-provided URLs, sentence
limit, no advice/performance claims, and no PII in the generated answer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

from groww_faq.guardrails.pii import check_pii

VALID_ROUTES = {"answer", "not_found", "refusal"}

_MD_LINK_RE = re.compile(r"\[[^\]]*\]\((?:https?://)[^)]+\)", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_LAST_UPDATED_LINE_RE = re.compile(
    r"(?im)^\s*Last updated from sources\s*:.*$"
)

_ABBREVIATION_RE = re.compile(
    r"\b(e\.g|i\.e|etc|vs|Mr|Mrs|Ms|Dr|Rs|Cr|Ltd|Inc|Co|No)\.",
    re.IGNORECASE,
)
_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s)")

# Advisory / performance-claim language. Factual corpus wording such as
# "exit load", "lock-in", and "returns are taxed" must not match these.
_BANNED_PATTERNS = [
    re.compile(r"\byou\s+should\b", re.IGNORECASE),
    re.compile(r"\b(?:we|i)\s+(?:recommend|suggest)\b", re.IGNORECASE),
    re.compile(r"\brecommend(?:s|ed|ing|ation|ations)?\b", re.IGNORECASE),
    re.compile(
        r"\bsuggest(?:s|ed|ing|ion|ions)?\s+(?:that\s+)?(?:you|buying|selling|holding|investing)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bguarantee(?:d|s)?\b", re.IGNORECASE),
    re.compile(r"\bassured\s+returns?\b", re.IGNORECASE),
    re.compile(r"\b(?:better|higher|best|superior)\s+returns?\b", re.IGNORECASE),
    re.compile(r"\boutperform(?:s|ed|ing)?\b", re.IGNORECASE),
    re.compile(r"\b(?:buy|sell|hold)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:will|would|can|could|is\s+expected\s+to)\s+(?:give|generate|earn|deliver|provide|yield)\b"
        r".{0,30}\breturns?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:expected|projected|guaranteed)\s+returns?\b", re.IGNORECASE
    ),
    re.compile(
        r"\breturns?\s+(?:are|is|will\s+be)\s+(?:expected|projected|guaranteed)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:will|would|can|could)\s+give\b.{0,30}\breturns?\b", re.IGNORECASE),
    re.compile(r"\binvestment\s+advice\b|\bfinancial\s+advice\b", re.IGNORECASE),
    re.compile(r"\bmy\s+advice\b", re.IGNORECASE),
]


@dataclass
class ValidationResult:
    """Serializable outcome of answer validation."""

    valid: bool
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    sanitized_answer: str = ""
    citation_url: str = ""
    last_updated: str = ""
    sentence_count: int = 0
    citation_chunk_id: str = ""
    urls_stripped: bool = False

    @property
    def passed(self) -> bool:
        return self.valid

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "checks": dict(self.checks),
            "errors": list(self.errors),
            "sanitized_answer": self.sanitized_answer,
            "citation_url": self.citation_url,
            "last_updated": self.last_updated,
            "sentence_count": self.sentence_count,
            "citation_chunk_id": self.citation_chunk_id,
            "urls_stripped": self.urls_stripped,
        }


def parse_json(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response (tolerates code fences)."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("LLM response was empty")

    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("LLM response did not contain a JSON object")

    payload = text[start : end + 1]
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM response was not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object")
    return parsed


# Alias used in some callers.
extract_json = parse_json


def _strip_urls(text: str) -> tuple[str, bool]:
    had = bool(_URL_RE.search(text) or _MD_LINK_RE.search(text))
    cleaned = _MD_LINK_RE.sub(" ", text)
    cleaned = _URL_RE.sub(" ", cleaned)
    return cleaned, had


def sanitize_generated_answer(answer: Any) -> tuple[str, bool]:
    """Remove any URLs and LLM-provided last-updated lines from the body."""
    if not isinstance(answer, str):
        return "", False
    text = _LAST_UPDATED_LINE_RE.sub(" ", answer)
    text, had_urls = _strip_urls(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return text.strip(), had_urls


def count_sentences(text: str) -> int:
    """Count sentences while guarding decimals/abbreviations and URLs."""
    if not isinstance(text, str) or not text.strip():
        return 0
    cleaned, _ = _strip_urls(text)
    cleaned = _LAST_UPDATED_LINE_RE.sub(" ", cleaned)
    # Protect decimals (0.74%) and common abbreviations/initials before split.
    cleaned = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", cleaned)
    cleaned = _ABBREVIATION_RE.sub(lambda m: f"{m.group(1)}<DOT>", cleaned)
    cleaned = _INITIAL_RE.sub(r"\1<DOT>", cleaned)
    segments = re.split(r"(?<=[.!?])\s+", cleaned.strip())
    return sum(
        1 for segment in segments if re.search(r"[A-Za-z0-9\u20b9]", segment or "")
    )


def has_advice_or_performance_claim(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    return any(pattern.search(text) is not None for pattern in _BANNED_PATTERNS)


def _context_field(item: Any, name: str) -> Any:
    if isinstance(item, dict):
        if name in item:
            return item.get(name)
        metadata = item.get("metadata")
        if isinstance(metadata, dict):
            return metadata.get(name)
        return None
    value = getattr(item, name, None)
    if value is not None:
        return value
    metadata = getattr(item, "metadata", None)
    if isinstance(metadata, dict):
        return metadata.get(name)
    return None


def _context_urls(context: Iterable[Any]) -> list[str]:
    urls: list[str] = []
    for item in context or []:
        url = _context_field(item, "source_url")
        if isinstance(url, str) and url:
            urls.append(url)
    return urls


def _derive_last_updated_and_chunk(
    citation_url: str, context: Iterable[Any]
) -> tuple[str, str]:
    for item in context or []:
        item_url = _context_field(item, "source_url")
        if item_url != citation_url:
            continue
        chunk_id = _context_field(item, "chunk_id") or ""
        fetched_at = _context_field(item, "fetched_at") or ""
        date_part = str(fetched_at)[:10]
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_part):
            return date_part, str(chunk_id)
    today = datetime.now(timezone.utc).date().isoformat()
    return today, ""


def validate_answer(
    parsed: Any,
    context: Iterable[Any],
    approved_urls: Iterable[str] | set[str] | list[str],
    *,
    max_sentences: int = 3,
) -> ValidationResult:
    """Validate a parsed LLM response against retrieved context + allowlist."""
    if isinstance(parsed, str):
        try:
            parsed = parse_json(parsed)
        except ValueError as exc:
            return ValidationResult(
                valid=False,
                checks={"json_valid": False},
                errors=[str(exc)],
            )
    if context is None:
        context_list: list[Any] = []
    elif isinstance(context, dict) or hasattr(context, "source_url"):
        context_list = [context]
    else:
        context_list = list(context)
    approved = set(approved_urls or [])
    context_urls = _context_urls(context_list)

    checks: dict[str, bool] = {
        "json_object": isinstance(parsed, dict),
        "route_valid": False,
        "answer_present": False,
        "citation_in_context": False,
        "citation_approved": False,
        "no_extra_urls": True,
        "sentence_limit": False,
        "no_advice_or_performance": True,
        "no_pii": True,
    }
    errors: list[str] = []

    if not isinstance(parsed, dict):
        errors.append("Response must be a JSON object.")
        return ValidationResult(valid=False, checks=checks, errors=errors)

    route = parsed.get("route")
    route_valid = isinstance(route, str) and route in VALID_ROUTES
    checks["route_valid"] = route_valid
    if not route_valid:
        errors.append(
            f"route must be one of {sorted(VALID_ROUTES)} (got {route!r})."
        )

    if route in {"not_found", "refusal"}:
        # No answer/citation claims required for safe refusal routes; the
        # service renders a deterministic template instead of LLM text.
        checks["answer_present"] = True
        checks["citation_in_context"] = True
        checks["citation_approved"] = True
        checks["sentence_limit"] = True
        if route_valid:
            return ValidationResult(
                valid=True,
                checks=checks,
                errors=errors,
                last_updated="",
            )
        return ValidationResult(valid=False, checks=checks, errors=errors)

    raw_answer = parsed.get("answer")
    checks["answer_present"] = isinstance(raw_answer, str) and bool(raw_answer.strip())
    if not checks["answer_present"]:
        errors.append("answer must be a non-empty string for route='answer'.")

    body, had_urls = sanitize_generated_answer(raw_answer)
    checks["no_extra_urls"] = True  # URLs were removed deterministically.
    urls_stripped = had_urls

    sentence_count = count_sentences(body)
    checks["sentence_limit"] = bool(body) and 0 < sentence_count <= int(max_sentences)
    if not checks["sentence_limit"]:
        errors.append(
            f"answer must be at most {max_sentences} sentence(s) (got {sentence_count})."
        )

    advice = has_advice_or_performance_claim(body)
    checks["no_advice_or_performance"] = not advice
    if advice:
        errors.append("answer contains advisory or performance-claim language.")

    pii = check_pii(body)
    checks["no_pii"] = not pii.detected
    if pii.detected:
        errors.append("answer contains prohibited personal identifiers.")

    citation_url = parsed.get("citation_url")
    if not isinstance(citation_url, str):
        citation_url = ""
    citation_url = citation_url.strip()
    checks["citation_in_context"] = bool(citation_url) and citation_url in context_urls
    checks["citation_approved"] = bool(citation_url) and citation_url in approved
    if not checks["citation_in_context"]:
        errors.append("citation_url must come from the retrieved context metadata.")
    if not checks["citation_approved"]:
        errors.append("citation_url must be one of the approved official source URLs.")

    last_updated, chunk_id = _derive_last_updated_and_chunk(citation_url, context_list)

    valid = all(checks.values()) and not errors
    return ValidationResult(
        valid=valid,
        checks=checks,
        errors=errors,
        sanitized_answer=body,
        citation_url=citation_url,
        last_updated=last_updated,
        sentence_count=sentence_count,
        citation_chunk_id=chunk_id,
        urls_stripped=urls_stripped,
    )
