"""Phase 5 — lightweight query analysis.

Detects scheme mentions from the ``config/sources.yaml`` aliases (with
``midcap`` normalized to ``mid cap``), extracts fact hints, and maps hints to
preferred ``fact_label`` values for a light re-rank during retrieval.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from groww_faq.config import Source, load_sources

_WS_RE = re.compile(r"\s+")
_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")


def normalize_text(text: str) -> str:
    """Lowercase/normalize text for alias and hint matching."""
    value = str(text or "").lower().replace("’", "'")
    value = _DASH_RE.sub(" ", value).replace("-", " ").replace("/", " ")
    value = re.sub(r"\bmidcap\b", "mid cap", value)
    return _WS_RE.sub(" ", value).strip()


# Canonical hint name, pattern (applied to normalized text), matching fact labels.
FACT_HINT_SPECS: tuple[tuple[str, re.Pattern[str], tuple[str, ...]], ...] = (
    ("expense ratio", re.compile(r"\bexpense\s+ratios?\b"), ("expense_ratio",)),
    ("exit load", re.compile(r"\bexit\s+loads?\b"), ("exit_load",)),
    (
        "sip",
        re.compile(r"\bsips?\b|\bsystematic\s+investment\s+plans?\b"),
        ("minimum_sip",),
    ),
    ("lock-in", re.compile(r"\block(?:ed)?\s*in\b"), ("lock_in",)),
    ("riskometer", re.compile(r"\briskometers?\b"), ("riskometer",)),
    ("benchmark", re.compile(r"\bbenchmarks?\b"), ("benchmark",)),
    (
        "fund manager",
        re.compile(r"\bfund\s+managers?\b|\bmanager\s+(?:name|of)\b"),
        ("fund_manager",),
    ),
    # No fact_label exists for these in the five-page corpus (statement/download gap).
    ("statement", re.compile(r"\bstatements?\b"), ()),
    ("download", re.compile(r"\bdownload(?:s|ed|ing)?\b"), ()),
)

FACT_HINT_LABELS: dict[str, tuple[str, ...]] = {
    name: labels for name, _, labels in FACT_HINT_SPECS
}


@dataclass
class QueryHints:
    """Structured hints extracted from a sanitized factual query."""

    scheme_name: str | None = None
    schemes: list[str] = field(default_factory=list)
    fact_hints: list[str] = field(default_factory=list)
    preferred_fact_labels: list[str] = field(default_factory=list)
    unmapped_fact_hints: list[str] = field(default_factory=list)
    matched_aliases: list[str] = field(default_factory=list)
    normalized_query: str = ""


def _source_terms(source: Source) -> list[str]:
    raw_terms: list[str] = list(source.aliases or [])
    if source.scheme_name:
        raw_terms.append(source.scheme_name)
    if source.name:
        raw_terms.append(source.name)

    terms: list[str] = []
    seen: set[str] = set()
    for term in raw_terms:
        normalized = normalize_text(term)
        if normalized and normalized not in seen:
            seen.add(normalized)
            terms.append(normalized)
    # Longest first so the most specific alias is recorded first.
    terms.sort(key=lambda value: (-len(value), value))
    return terms


def _alias_matches(normalized_query: str, normalized_alias: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(normalized_alias)}s?(?![a-z0-9])"
    return re.search(pattern, normalized_query) is not None


def analyze_query(
    query: str,
    sources: list[Source] | None = None,
) -> QueryHints:
    """Return scheme and fact hints for a query (deterministic, no LLM)."""
    source_list = list(sources) if sources is not None else load_sources()
    normalized = normalize_text(query)

    schemes: list[str] = []
    matched_aliases: list[str] = []
    for source in source_list:
        matches = [
            term
            for term in _source_terms(source)
            if _alias_matches(normalized, term)
        ]
        if matches:
            schemes.append(source.display_name())
            matched_aliases.extend(matches)

    fact_hints: list[str] = []
    preferred_labels: list[str] = []
    unmapped_hints: list[str] = []
    for name, pattern, labels in FACT_HINT_SPECS:
        if pattern.search(normalized):
            fact_hints.append(name)
            if labels:
                for label in labels:
                    if label not in preferred_labels:
                        preferred_labels.append(label)
            else:
                unmapped_hints.append(name)

    return QueryHints(
        scheme_name=schemes[0] if len(schemes) == 1 else None,
        schemes=schemes,
        fact_hints=fact_hints,
        preferred_fact_labels=preferred_labels,
        unmapped_fact_hints=unmapped_hints,
        matched_aliases=matched_aliases,
        normalized_query=normalized,
    )
