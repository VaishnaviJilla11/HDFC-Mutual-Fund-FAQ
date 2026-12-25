"""Centralized facts-only refusal / not-found templates (Phase 6).

Official links come from ``config.yaml guardrails`` when configured; empty
values fall back to the AMC overview URL from ``config/sources.yaml``.
"""

from __future__ import annotations

from typing import Any, Iterable
from urllib.parse import quote_plus

from groww_faq.config import Source
from groww_faq.retrieval.query_analysis import analyze_query

DISCLAIMER = "Facts-only. No investment advice."
_AMC_FALLBACK = "https://groww.in/mutual-funds/amc/hdfc-mutual-funds"


def _is_official(url: str) -> bool:
    return isinstance(url, str) and url.startswith("https://groww.in/")


def amc_overview_url(sources: list[Source] | None) -> str:
    for source in sources or []:
        if source.page_type == "amc_overview":
            return source.url
    for source in sources or []:
        if "mutual-funds/amc/" in source.url:
            return source.url
    return _AMC_FALLBACK


def approved_urls(sources: list[Source] | None) -> set[str]:
    return {source.url for source in (sources or [])}


def education_link(cfg: dict[str, Any], sources: list[Source] | None) -> str:
    fallback = amc_overview_url(sources)
    configured = str((cfg.get("guardrails") or {}).get("education_url") or "").strip()
    return configured if _is_official(configured) else fallback


def _scheme_source_for_query(
    query: str, sources: list[Source] | None
) -> Source | None:
    if not sources or not query:
        return None
    hints = analyze_query(query, sources)
    if len(hints.schemes) != 1:
        return None
    wanted = hints.schemes[0]
    for source in sources:
        if source.display_name() == wanted:
            return source
    return None


def factsheet_link(
    cfg: dict[str, Any], sources: list[Source] | None, query: str = ""
) -> str:
    fallback = amc_overview_url(sources)
    scheme = _scheme_source_for_query(query, sources)
    scheme_url = scheme.url if scheme else fallback

    configured = str(
        (cfg.get("guardrails") or {}).get("factsheet_url_template") or ""
    ).strip()
    if not configured:
        return scheme_url

    if "{" in configured:
        values = {
            "scheme_name": quote_plus(scheme.display_name()) if scheme else "",
            "raw_scheme_name": scheme.display_name() if scheme else "",
            "scheme_url": scheme_url,
            "source_id": scheme.source_id if scheme else "",
            "query": quote_plus(query or ""),
        }
        try:
            configured = configured.format(**values)
        except (KeyError, IndexError, ValueError):
            return scheme_url

    return configured if _is_official(configured) else scheme_url


def best_match_url(
    matches: Iterable[Any] | None,
    sources: list[Source] | None,
    cfg: dict[str, Any] | None = None,
) -> str:
    """Return the best retrieved approved URL, else the AMC overview fallback."""
    allowed = approved_urls(sources)
    for match in matches or []:
        if isinstance(match, dict):
            url = match.get("source_url")
        else:
            url = getattr(match, "source_url", None)
        if isinstance(url, str) and url in allowed:
            return url
    return amc_overview_url(sources)


def opinion_body(education_url: str) -> str:
    url = education_url if _is_official(education_url) else _AMC_FALLBACK
    return (
        "I can only share facts from official Groww pages and can't give investment "
        f"advice or recommendations. For general investor education, see: "
        f"[official page]({url}). {DISCLAIMER}"
    )


def performance_body(factsheet_url: str) -> str:
    url = factsheet_url if _is_official(factsheet_url) else _AMC_FALLBACK
    return (
        "I can't calculate or compare returns or make performance claims. Please "
        f"refer to the official factsheet on the scheme page: "
        f"[official page]({url}). {DISCLAIMER}"
    )


def pii_body() -> str:
    return (
        "Please don't share PAN, Aadhaar, account numbers, OTPs, emails, or phone "
        "\u2014 I can't accept or store them. I can answer factual questions about the "
        "listed HDFC Mutual Fund schemes using official Groww pages."
    )


def not_found_body(best_matching_approved_url: str) -> str:
    url = (
        best_matching_approved_url
        if _is_official(best_matching_approved_url)
        else _AMC_FALLBACK
    )
    return (
        "I couldn't find that in the approved HDFC Mutual Fund pages I can use. "
        f"You can check the official page here: [official page]({url}). {DISCLAIMER}"
    )


def out_of_scope_body() -> str:
    return (
        "I'm a facts-only assistant for the listed HDFC Mutual Fund schemes. Try "
        "asking about expense ratio, exit load, minimum SIP, lock-in, riskometer, "
        f"or benchmark. {DISCLAIMER}"
    )


def temporary_unavailable_body(link_url: str) -> str:
    url = link_url if _is_official(link_url) else _AMC_FALLBACK
    return (
        "I'm temporarily unable to generate an answer right now. You can check the "
        f"official page here: [official page]({url}). {DISCLAIMER}"
    )


# Short aliases for callers/tests.
opinion_or_portfolio_body = opinion_body
opinion = opinion_body
performance = performance_body
pii = pii_body
not_found = not_found_body
out_of_scope = out_of_scope_body
