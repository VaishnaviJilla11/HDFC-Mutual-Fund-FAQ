"""Deterministic intent router / guardrails for Phase 6.

Order (first match wins):
    pii -> performance -> opinion_or_portfolio -> out_of_scope -> factual

The rules are intentionally conservative: advisory/performance-sounding
queries are refused, while factual questions about the allowlisted schemes or
their fact labels reach retrieval. No LLM call is required for routing.
"""

from __future__ import annotations

import re

from groww_faq.config import Source, load_sources
from groww_faq.guardrails.pii import check_pii
from groww_faq.retrieval.query_analysis import analyze_query

INTENTS = ("pii", "performance", "opinion_or_portfolio", "out_of_scope", "factual")

_WS_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    value = str(text or "").lower().replace("\u2019", "'")
    value = return_dashed(value)
    return _WS_RE.sub(" ", value).strip()


def return_dashed(value: str) -> str:
    return value.replace("\u2013", "-").replace("\u2014", "-")


_PERFORMANCE_PATTERNS = [
    re.compile(r"\breturns?\b", re.IGNORECASE),
    re.compile(r"\bcagr\b", re.IGNORECASE),
    re.compile(r"\bxirr\b", re.IGNORECASE),
    re.compile(r"\babsolute\s+returns?\b", re.IGNORECASE),
    re.compile(r"\bannuali[sz]ed\b", re.IGNORECASE),
    re.compile(r"\bprofit(?:s|able)?\b", re.IGNORECASE),
    re.compile(r"\bperform(?:s|ed|ing|ance)?\b", re.IGNORECASE),
    re.compile(
        r"\bwhich\b.{0,60}\b(?:gave|gives|given|delivered|earned|has\s+given|had)\b"
        r".{0,40}\b(?:more|better|higher|best)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bwhich\b.{0,60}\b(?:gave|delivered|earned)\s+more\b", re.IGNORECASE),
    re.compile(r"\bcompare\b.{0,50}\b(?:returns?|performance|profits?)\b", re.IGNORECASE),
    re.compile(r"\b(?:1|2|3|5|10)[\s-]*(?:year|yr)s?\s+returns?\b", re.IGNORECASE),
    re.compile(
        r"\bhow\s+much\s+(?:will|would|could|can|might)\b.{0,70}\bgrow\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:future|expected|projected|guaranteed)\s+returns?\b", re.IGNORECASE
    ),
]

_OPINION_PATTERNS = [
    re.compile(
        r"\bshould\s+i\s+(?:buy|sell|hold|invest|start|stop|switch|redeem|choose|pick|"
        r"add|continue|exit|stay|book|withdraw)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bshould\s+(?:one|we|investors?)\s+(?:buy|sell|hold|invest|start|stop|switch|redeem)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bis\s+it\s+(?:good|safe|right|worth|suitable|wise)\s+(?:to|for)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:good|safe|right|worth|suitable|wise)\s+(?:for\s+me|for\s+my|to\s+"
        r"(?:buy|sell|hold|invest|start|stop|switch|redeem))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:good|bad)\s+(?:investment|option|choice|fund|scheme)\b", re.IGNORECASE
    ),
    re.compile(
        r"\bis\s+[^?.!]{1,65}\b(?:good|bad|safe|risky|right|worth|suitable)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\brecommend(?:s|ed|ing|ation|ations)?\b", re.IGNORECASE
    ),
    re.compile(
        r"\bsuggest(?:s|ed|ing|ion|ions)?\b.{0,45}\b(?:fund|scheme|portfolio|invest|buy|sell)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhich\b.{0,55}\b(?:fund|scheme)\b.{0,35}\b(?:best|better)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhich\b.{0,35}\b(?:fund|scheme)\s+is\s+(?:best|better)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:best|top)\s+(?:fund|scheme|mutual\s+fund)\b", re.IGNORECASE),
    re.compile(r"\bmy\s+portfolio\b", re.IGNORECASE),
    re.compile(r"\bmy\s+(?:investment|money)\b", re.IGNORECASE),
    re.compile(r"\badd\b.{0,35}\bto\s+my\s+portfolio\b", re.IGNORECASE),
    re.compile(r"\bbuy\s+or\s+sell\b", re.IGNORECASE),
    re.compile(
        r"\bworth\s+(?:investing|buying|holding|keeping)\b", re.IGNORECASE
    ),
    re.compile(r"\binvestment\s+advice\b|\bfinancial\s+advice\b", re.IGNORECASE),
    re.compile(r"\bgood\s+to\s+invest\b", re.IGNORECASE),
]

_FACT_KEYWORD_RE = re.compile(
    r"\b(?:"
    r"expense(?:\s+ratios?)?|exit\s+loads?|minimum\s+sips?|sips?|"
    r"systematic\s+investment\s+plans?|lock[\s-]?in|riskometers?|benchmarks?|"
    r"statements?|downloads?|funds?|schemes?|amc|mutual\s+funds?|aums?|navs?|"
    r"ratings?|fund\s+size|tax\s+implications?|stamp\s+duty|category|"
    r"investment\s+objectives?|asset\s+management|incorporations?|trustees?|"
    r"sponsors?|compliance\s+officers?|investor\s+service\s+officers?|"
    r"address(?:es)?|ceos?|cios?|mds?|how\s+to\s+invest|redeem(?:ption)?|"
    r"expense|loads?"
    r")\b",
    re.IGNORECASE,
)


def _matches_any(patterns: list[re.Pattern[str]], text: str) -> bool:
    return any(pattern.search(text) is not None for pattern in patterns)


def classify(
    query: str,
    sources: list[Source] | None = None,
    *,
    pii_detected: bool | None = None,
) -> str:
    """Classify a query into one of :data:`INTENTS`."""
    raw = "" if query is None else str(query)

    if pii_detected is None:
        pii_detected = check_pii(raw).detected
    if pii_detected:
        return "pii"

    text = _normalize(raw)
    if not text:
        return "out_of_scope"

    if _matches_any(_PERFORMANCE_PATTERNS, text):
        return "performance"
    if _matches_any(_OPINION_PATTERNS, text):
        return "opinion_or_portfolio"

    source_list = list(sources) if sources is not None else load_sources()
    hints = analyze_query(raw, source_list)
    has_scheme = bool(hints.schemes)
    has_fact_hint = bool(hints.fact_hints)
    if not (has_scheme or has_fact_hint or _FACT_KEYWORD_RE.search(text)):
        return "out_of_scope"

    return "factual"


# Convenient aliases.
classify_intent = classify
route_intent = classify
route = classify
