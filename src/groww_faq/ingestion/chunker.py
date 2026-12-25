"""Phase 2 — structure-aware fact chunking.

Reads the Phase 1 saved artifacts only (no network calls):

- ``data/phase1_loading/raw_html/<source_id>.html``
- ``data/phase1_loading/documents.jsonl``
- ``data/phase1_loading/extracted_text/<source_id>.txt`` (used for offsets and fallback)

and writes:

- ``data/phase2_chunking/chunks.jsonl``
- ``data/phase2_chunking/chunks_preview.md``

Groww scheme pages are built from labelled blocks (header pills, fund detail
cards, definition lists, exit-load sections, benchmark rows).  Instead of
fixed-width splitting, each block becomes one small fact chunk whose text names
the scheme/page and keeps the value exactly as shown on the page.  Tables on
the AMC overview page become one chunk per fund row without return columns, and
section narratives become heading/paragraph chunks.  A heading-based recursive
fallback is used when structure extraction yields too few chunks or when
``chunking.strategy`` is set to ``heading_recursive``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from pydantic import BaseModel

from groww_faq.config import ROOT, Source, load_config, load_sources, resolve_path
from groww_faq.logging_utils import get_logger

logger = get_logger(__name__)

# Site chrome removed during DOM cleaning. Keep <header>: it carries the scheme
# name and pills such as "ELSS • 3Y Lock-in" / "Very High Risk".
NOISE_CLASS_PREFIXES = (
    "header2025_",
    "footer",
    "loggedout_nav",
    "lne123loader",
)
STRIP_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "template",
    "canvas",
    "iframe",
    "nav",
    "footer",
    "aside",
)

# Starter fact label map, extended with labels observed on the five pages.
FACT_LABELS = {
    "expense ratio": "expense_ratio",
    "expense ratio (regular": "expense_ratio_regular",
    "exit load": "exit_load",
    "min. for sip": "minimum_sip",
    "minimum sip": "minimum_sip",
    "min sip": "minimum_sip",
    "min. for 1st investment": "minimum_investment",
    "min. for 2nd investment": "minimum_investment",
    "minimum investment": "minimum_investment",
    "lock-in": "lock_in",
    "lock in": "lock_in",
    "lockin": "lock_in",
    "riskometer": "riskometer",
    "risk level": "riskometer",
    "fund benchmark": "benchmark",
    "benchmark": "benchmark",
    "fund size": "fund_size",
    "aum": "aum",
    "no of schemes": "scheme_count",
    "amc age": "amc_age",
    "nav": "nav",
    "rating": "rating",
    "category": "category",
    "plan": "plan",
    "scheme type": "scheme_type",
    "stamp duty": "stamp_duty",
    "tax implication": "tax_implication",
    "investment objective": "investment_objective",
    "fund manager": "fund_manager",
    "current fund manager": "fund_manager",
}

DISPLAY_LABELS = {
    "min. for sip": "Minimum SIP",
    "minimum sip": "Minimum SIP",
    "min. for 1st investment": "Minimum investment (1st)",
    "min. for 2nd investment": "Minimum investment (2nd)",
    "fund size (aum)": "Fund size (AUM)",
    "fund benchmark": "Fund benchmark",
    "stamp duty on investment": "Stamp duty on investment",
    "tax implication": "Tax implication",
    "investment objective": "Investment Objective",
    "expense ratio": "Expense ratio",
    "exit load": "Exit load",
    "rating": "Rating",
    "nav": "NAV",
}

SECTION_BY_FACT = {
    "expense_ratio": "Expense ratio",
    "exit_load": "Exit load",
    "minimum_sip": "Minimum investments",
    "minimum_investment": "Minimum investments",
    "lock_in": "Lock-in",
    "riskometer": "Riskometer",
    "benchmark": "Fund benchmark",
    "category": "Scheme profile",
    "scheme_type": "Scheme profile",
    "stamp_duty": "Stamp duty",
    "tax_implication": "Tax implication",
    "investment_objective": "Investment Objective",
    "nav": "Fund details",
    "rating": "Fund details",
    "fund_size": "Fund details",
    "fund_manager": "Fund management",
}

HEADING_HINTS = (
    "minimum investments",
    "fund details",
    "exit load, stamp duty and tax",
    "investment objective",
    "fund benchmark",
    "understand terms",
    "returns and rankings",
    "fund house",
    "fund management",
    "about",
    "overview",
    "key information",
    "how to invest",
    "fund list",
)

_FUND_ROW_SKIP_LABELS = {"view all", "see more", "see all", ""}


class ChunkRecord(BaseModel):
    """Schema for one line in ``chunks.jsonl``."""

    chunk_id: str
    source_id: str
    source_url: str
    page_type: str
    scheme_name: str
    section: str
    fact_label: str
    text: str
    token_count: int
    char_start: int
    char_end: int
    fetched_at: str
    content_sha256: str


@dataclass
class FactDraft:
    """A pre-chunk extracted fact/section from one source page."""

    section: str
    fact_label: str
    display_label: str
    value: str
    probe: str | None = None


@dataclass
class SourceContext:
    source: Source
    document: dict[str, Any]
    source_text: str
    source_url: str
    page_type: str
    scheme_name: str
    fetched_at: str
    content_sha256: str
    max_tokens: int
    overlap_tokens: int
    min_chunk_chars: int

    @property
    def max_chars(self) -> int:
        return self.max_tokens * 4

    @property
    def overlap_chars(self) -> int:
        return self.overlap_tokens * 4


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def normalize_ws(text: str | None) -> str:
    """Collapse all whitespace runs to single spaces and trim."""
    return " ".join((text or "").split())


def slugify_label(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", normalize_ws(label).lower()).strip("_")
    return slug or "unknown"


def canonical_fact_label(raw_label: str) -> str:
    """Map a page label to a stable machine ``fact_label``."""
    norm = normalize_ws(raw_label).lower().rstrip(":").strip()
    for key in sorted(FACT_LABELS, key=len, reverse=True):
        if norm == key or norm.startswith(key):
            return FACT_LABELS[key]
    return slugify_label(raw_label)


def display_label_for(raw_label: str, fact_label: str | None = None) -> str:
    key = normalize_ws(raw_label).lower().rstrip(":").strip()
    if key in DISPLAY_LABELS:
        return DISPLAY_LABELS[key]
    if fact_label and fact_label in {"expense_ratio", "exit_load"}:
        return normalize_ws(raw_label).rstrip(":")
    return normalize_ws(raw_label).rstrip(":")


def estimate_tokens(text: str) -> int:
    """Approximate token count: 1 token ≈ 4 characters."""
    return max(1, len(text) // 4)


def make_chunk_id(source_url: str, section: str, fact_label: str, text: str) -> str:
    payload = f"{source_url}|{section}|{fact_label}|{normalize_ws(text)}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def compose_text(name: str, label: str, body: str) -> str:
    body = normalize_ws(body)
    text = f"{name} — {label}: {body}"
    if not text.endswith((".", "!", "?")):
        text += "."
    return text


def _tail_words(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    words = text.split()
    out: list[str] = []
    total = 0
    for word in reversed(words):
        extra = len(word) + (1 if out else 0)
        if total + extra <= max_chars:
            out.insert(0, word)
            total += extra
        else:
            break
    return " ".join(out)


def _split_long_unit(unit: str, budget: int) -> list[str]:
    """Split a single very long sentence into word-bounded pieces <= budget."""
    if len(unit) <= budget:
        return [unit]
    out: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for word in unit.split():
        while len(word) > budget:
            if cur:
                out.append(" ".join(cur))
                cur, cur_len = [], 0
            out.append(word[:budget])
            word = word[budget:]
        if not word:
            continue
        extra = len(word) + (1 if cur else 0)
        if cur and cur_len + extra > budget:
            out.append(" ".join(cur))
            cur, cur_len = [word], len(word)
        else:
            cur.append(word)
            cur_len += extra
    if cur:
        out.append(" ".join(cur))
    return [piece for piece in out if piece]


def split_text_with_overlap(body: str, budget_chars: int, overlap_chars: int) -> list[str]:
    """Split normalized text on sentence/word boundaries with trailing overlap."""
    body = normalize_ws(body)
    if not body:
        return []
    if len(body) <= budget_chars:
        return [body]

    budget = max(40, budget_chars)
    overlap_budget = min(max(0, overlap_chars), budget // 3)

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
    if not sentences:
        sentences = [body]
    units: list[str] = []
    for sentence in sentences:
        if len(sentence) <= budget:
            units.append(sentence)
        else:
            units.extend(_split_long_unit(sentence, budget))

    parts: list[str] = []
    cur = ""
    for unit in units:
        if not cur:
            cur = unit
        elif len(cur) + 1 + len(unit) <= budget:
            cur = f"{cur} {unit}"
        else:
            parts.append(cur)
            overlap = _tail_words(cur, overlap_budget)
            if overlap and len(overlap) < len(cur) and len(overlap) + 1 + len(unit) <= budget:
                cur = f"{overlap} {unit}"
            else:
                cur = unit
    if cur:
        parts.append(cur)
    return parts


def split_long_chunk(
    name: str,
    label: str,
    body: str,
    max_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, str]]:
    """Build one or more chunk texts from a body, respecting ``max_tokens``.

    Returns ``(text, body_part)`` pairs.  Short label-value pairs stay intact;
    long bodies split on sentence boundaries with trailing overlap and a part
    marker so every chunk id and preview entry is distinct.
    """
    max_chars = max_tokens * 4
    overlap_chars = overlap_tokens * 4
    reserve = len(f"{name} — {label} (part 99/99): ") + 1
    budget = max(80, max_chars - reserve)
    parts = split_text_with_overlap(body, budget, overlap_chars)
    total = len(parts)
    out: list[tuple[str, str]] = []
    for idx, part in enumerate(parts, 1):
        part_label = label if total == 1 else f"{label} (part {idx}/{total})"
        text = compose_text(name, part_label, part)
        # Extremely long names/labels can shrink the budget; keep a safe guard.
        if len(text) > max_chars:
            room = max(20, max_chars - len(f"{name} — {part_label}: ") - 1)
            pieces = _split_long_unit(part, room)
            for sub_idx, piece in enumerate(pieces, 1):
                sub_label = (
                    part_label
                    if len(pieces) == 1
                    else f"{part_label} [part {sub_idx}/{len(pieces)}]"
                )
                out.append((compose_text(name, sub_label, piece), piece))
        else:
            out.append((text, part))
    return out


def find_char_span(source_text: str, probe: str | None) -> tuple[int, int]:
    """Locate a value in the Phase 1 extracted text; ``(0, 0)`` if absent."""
    probe = normalize_ws(probe)
    if not source_text or not probe:
        return 0, 0
    idx = source_text.find(probe)
    if idx >= 0:
        return idx, idx + len(probe)
    # Try a shorter prefix for prose values whose HTML was split across lines.
    snippet = probe[:80].strip()
    if len(snippet) >= 20:
        idx = source_text.find(snippet)
        if idx >= 0:
            return idx, idx + len(snippet)
    return 0, 0


def _class_list(el: Any) -> list[str]:
    classes = el.get("class") or []
    if isinstance(classes, str):
        return [classes]
    return [str(c) for c in classes]


def has_class_prefix(el: Any, prefix: str) -> bool:
    return any(c.lower().startswith(prefix.lower()) for c in _class_list(el))


def has_class_containing(el: Any, needle: str) -> bool:
    return any(needle.lower() in c.lower() for c in _class_list(el))


def find_by_class_prefix(soup: BeautifulSoup, prefix: str) -> list[Any]:
    return [
        el
        for el in soup.find_all(True)
        if el.attrs is not None and has_class_prefix(el, prefix)
    ]


# ---------------------------------------------------------------------------
# DOM parsing and structure-aware extraction
# ---------------------------------------------------------------------------


def parse_html(raw_html: str) -> BeautifulSoup:
    """Parse saved HTML and remove scripts, chrome, navigation, footer."""
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(STRIP_TAGS):
        tag.decompose()
    for el in list(soup.find_all(True)):
        if el.attrs is None:
            continue
        if any(has_class_prefix(el, prefix) for prefix in NOISE_CLASS_PREFIXES):
            el.decompose()
    return soup


def _text(el: Any) -> str:
    return normalize_ws(el.get_text(" ", strip=True))


def _scheme_drafts(soup: BeautifulSoup) -> list[FactDraft]:
    drafts: list[FactDraft] = []

    def add(
        section: str,
        raw_label: str,
        value: str,
        *,
        fact_label: str | None = None,
        display_label: str | None = None,
        probe: str | None = None,
    ) -> None:
        value = normalize_ws(value)
        if not value:
            return
        canonical = fact_label or canonical_fact_label(raw_label)
        label = display_label or display_label_for(raw_label, canonical)
        drafts.append(
            FactDraft(
                section=section,
                fact_label=canonical,
                display_label=label,
                value=value,
                probe=probe if probe is not None else value,
            )
        )

    # 1) Header pills: category, scheme type, lock-in badge, risk level.
    header = soup.find("header") or soup
    pill_els = header.select('ul[class*="pills_container"] li')
    if not pill_els:
        pill_els = header.select('[class*="pill12Pill"]')
    pills = [_text(el) for el in pill_els if _text(el)]
    scheme_type_set = False
    for pill in pills:
        low = pill.lower()
        if "lock-in" in low or "lock in" in low:
            add("Lock-in", "lock-in", pill, fact_label="lock_in", display_label="Lock-in")
        elif low.endswith("risk") or "riskometer" in low:
            add("Riskometer", "riskometer", pill, fact_label="riskometer", display_label="Riskometer")
        elif low in {"equity", "debt", "hybrid", "commodities", "other"}:
            add("Scheme profile", "category", pill, fact_label="category", display_label="Category")
        elif not scheme_type_set:
            add(
                "Scheme profile",
                "scheme type",
                pill,
                fact_label="scheme_type",
                display_label="Scheme type",
            )
            scheme_type_set = True

    # 2) Fund detail label/value cards.
    for container in find_by_class_prefix(soup, "fundDetails_fundDetailsContainer"):
        for item in container.find_all(recursive=False):
            label_el = next(
                (el for el in item.find_all(True) if has_class_prefix(el, "fundDetails_detailLabel")),
                None,
            )
            if label_el is None:
                continue
            raw_label = _text(label_el)
            value_el = next(
                (
                    ch
                    for ch in item.find_all(recursive=False)
                    if ch is not label_el and _text(ch)
                ),
                None,
            )
            if value_el is None:
                continue
            value = _text(value_el)
            if raw_label.lower().startswith("nav"):
                date_part = raw_label.split(":", 1)[1].strip() if ":" in raw_label else ""
                display = f"NAV ({date_part})" if date_part else "NAV"
                add("Fund details", "nav", value, fact_label="nav", display_label=display)
            else:
                add("Fund details", raw_label, value)

    # 3) Minimum investments definition list (dt/dd pairs).
    for container in find_by_class_prefix(soup, "minInvestments_tableContainer"):
        for dt in container.find_all("dt"):
            dd = dt.find_next_sibling("dd") or dt.find_next("dd")
            if dd is None:
                continue
            raw_label = _text(dt)
            value = _text(dd)
            add("Minimum investments", raw_label, value)

    # 4) Exit load / stamp duty / tax implication sections.
    for container in find_by_class_prefix(soup, "exitLoadStampDutyTax_contentContainer"):
        for sec in find_by_class_prefix(container, "exitLoadStampDutyTax_section"):
            heading_el = sec.find("h4")
            if heading_el is None:
                continue
            heading = _text(heading_el)
            value_el = sec.find("div")
            value_text = _text(value_el) if value_el is not None else ""
            if ":" in heading:
                raw_label, value = heading.split(":", 1)
                raw_label, value = normalize_ws(raw_label), normalize_ws(value)
                if not value:
                    value = value_text
            else:
                raw_label, value = heading, value_text
            if not value:
                continue
            canonical = canonical_fact_label(raw_label)
            section = SECTION_BY_FACT.get(canonical, display_label_for(raw_label, canonical))
            add(section, raw_label, value)

    # 5) Fund benchmark row (ignore the external SID link).
    for row in find_by_class_prefix(soup, "investmentObjective_benchmarkRow"):
        spans = [span for span in row.find_all("span") if _text(span)]
        if len(spans) >= 2:
            raw_label = _text(spans[0])
            value = _text(spans[-1])
            add(
                "Fund benchmark",
                raw_label,
                value,
                fact_label="benchmark",
                display_label="Fund benchmark",
            )

    # 6) Investment Objective narrative only (skip the "About" paragraph whose
    #    AMC-level AUM conflicts with the scheme AUM card).
    for title in find_by_class_prefix(soup, "investmentObjective_readMoreTitle"):
        title_text = _text(title)
        if title_text.lower() != "investment objective":
            continue
        sibling = title.find_next_sibling()
        value = _text(sibling) if sibling is not None else ""
        add(
            "Investment Objective",
            title_text,
            value,
            fact_label="investment_objective",
            display_label="Investment Objective",
        )

    return drafts


def _amc_stats_drafts(soup: BeautifulSoup) -> list[FactDraft]:
    drafts: list[FactDraft] = []
    h1 = soup.find("h1")
    section = h1.find_parent("section") if h1 is not None else None
    if section is None:
        return drafts
    for item in find_by_class_prefix(section, "amcMainPage_infoContainerItem"):
        parts = [ch for ch in item.find_all(recursive=False) if _text(ch)]
        if len(parts) < 2:
            continue
        raw_label = _text(parts[0])
        value = _text(parts[1])
        canonical = {
            "aum": "aum",
            "no of schemes": "scheme_count",
            "amc age": "amc_age",
        }.get(raw_label.lower(), slugify_label(raw_label))
        drafts.append(
            FactDraft(
                section="AMC overview",
                fact_label=canonical,
                display_label=raw_label,
                value=value,
                probe=value,
            )
        )
    return drafts


def _amc_about_drafts(soup: BeautifulSoup) -> list[FactDraft]:
    drafts: list[FactDraft] = []
    h1 = soup.find("h1")
    section = h1.find_parent("section") if h1 is not None else None
    if section is None:
        return drafts
    for p in section.find_all("p"):
        value = _text(p)
        if not value:
            continue
        drafts.append(
            FactDraft(
                section="About HDFC Mutual Fund",
                fact_label="about",
                display_label="About HDFC Mutual Fund",
                value=value,
                probe=value[:80],
            )
        )
    return drafts


def _table_rows(table: Any) -> list[list[str]]:
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = [
            normalize_ws(re.sub(r"\s*See more\s*$", "", c.get_text(" ", strip=True)))
            for c in tr.find_all(["th", "td"], recursive=False)
        ]
        if any(cells):
            rows.append(cells)
    return rows


def _find_main_fund_table(soup: BeautifulSoup) -> Any:
    for table in soup.find_all("table"):
        rows = _table_rows(table)
        if not rows:
            continue
        headers = [h.lower() for h in rows[0]]
        if "fund name" in headers and "category" in headers:
            return table
    return None


def _amc_fund_table_drafts(soup: BeautifulSoup) -> list[FactDraft]:
    drafts: list[FactDraft] = []
    table = _find_main_fund_table(soup)
    if table is None:
        return drafts
    rows = _table_rows(table)
    headers = rows[0]
    header_lower = [h.lower() for h in headers]
    for cells in rows[1:]:
        if len(cells) < 2:
            continue
        first = cells[0].strip()
        if first.lower() in _FUND_ROW_SKIP_LABELS:
            continue
        row = {header_lower[i]: cells[i] for i in range(min(len(headers), len(cells)))}
        fund_name = row.get("fund name", first)
        if not fund_name or fund_name.lower() in _FUND_ROW_SKIP_LABELS:
            continue
        parts: list[str] = []
        for idx, header in enumerate(headers):
            if idx == 0:
                continue
            if "return" in header.lower():
                # Deliberately skip performance/return columns.
                continue
            value = cells[idx] if idx < len(cells) else ""
            if not value or value in {"--", "-"}:
                continue
            parts.append(f"{header}: {value}")
        if not parts:
            continue
        drafts.append(
            FactDraft(
                section="Fund list",
                fact_label="fund_list_entry",
                display_label=f"{fund_name} (fund list)",
                value="; ".join(parts),
                probe=fund_name,
            )
        )
    return drafts


def _amc_key_info_drafts(soup: BeautifulSoup) -> list[FactDraft]:
    drafts: list[FactDraft] = []
    key_table = None
    for table in soup.find_all("table"):
        if has_class_containing(table, "keyInfoTable"):
            key_table = table
            break
    if key_table is None:
        for table in soup.find_all("table"):
            rows = _table_rows(table)
            if rows and rows[0] and rows[0][0].lower() == "mutual fund name":
                key_table = table
                break
    if key_table is None:
        return drafts
    for tr in key_table.find_all("tr"):
        # Some Groww rows wrap extra <td>s in <div>s, so search all descendants.
        cells = [normalize_ws(c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
        cells = [c for c in cells if c]
        if len(cells) < 2:
            continue
        raw_label = cells[0]
        value = "; ".join(cells[1:])
        canonical = canonical_fact_label(raw_label)
        drafts.append(
            FactDraft(
                section="Key information",
                fact_label=canonical,
                display_label=raw_label,
                value=value,
                probe=cells[1] if len(cells) > 1 else value,
            )
        )
    return drafts


def _amc_how_to_invest_drafts(soup: BeautifulSoup) -> list[FactDraft]:
    drafts: list[FactDraft] = []
    heading = None
    for h2 in soup.find_all("h2"):
        if _text(h2).lower().startswith("how to invest in hdfc mutual funds"):
            heading = h2
            break
    if heading is None:
        return drafts
    container = heading.find_next_sibling("div")
    if container is None:
        return drafts
    blocks: list[str] = []
    for el in container.find_all(["p", "li", "h3", "h4"]):
        if el.name == "li" and el.find_parent("li") is not None:
            continue
        txt = _text(el)
        if not txt:
            continue
        if el.name in {"h3", "h4"}:
            blocks.append(txt.rstrip(":") + ":")
        elif el.name == "li":
            blocks.append(txt.rstrip(".") + ".")
        else:
            blocks.append(txt)
    body = normalize_ws(" ".join(blocks))
    if body:
        drafts.append(
            FactDraft(
                section="How to invest",
                fact_label="how_to_invest",
                display_label="How to invest in HDFC Mutual Funds",
                value=body,
                probe=blocks[0][:80] if blocks else body[:80],
            )
        )
    return drafts


def extract_structured_drafts(soup: BeautifulSoup, source: Source) -> list[FactDraft]:
    """Extract all FactDrafts from a parsed page based on ``page_type``."""
    if source.page_type == "scheme":
        return _scheme_drafts(soup)
    if source.page_type == "amc_overview":
        drafts: list[FactDraft] = []
        drafts.extend(_amc_stats_drafts(soup))
        drafts.extend(_amc_about_drafts(soup))
        drafts.extend(_amc_fund_table_drafts(soup))
        drafts.extend(_amc_key_info_drafts(soup))
        drafts.extend(_amc_how_to_invest_drafts(soup))
        return drafts
    h1 = soup.find("h1")
    name = source.display_name() or (_text(h1) if h1 is not None else source.source_id)
    body = normalize_ws(soup.get_text(" ", strip=True))
    if not body:
        return []
    return [
        FactDraft(
            section="Overview",
            fact_label="overview",
            display_label="Overview",
            value=body,
        )
    ]


# ---------------------------------------------------------------------------
# Draft -> ChunkRecord conversion
# ---------------------------------------------------------------------------


def _build_context(
    source: Source,
    document: dict[str, Any],
    cfg: dict[str, Any],
    source_text: str,
    *,
    scheme_name: str | None = None,
) -> SourceContext:
    chunk_cfg = cfg.get("chunking", {})
    return SourceContext(
        source=source,
        document=document,
        source_text=source_text,
        source_url=source.url or str(document.get("url") or ""),
        page_type=source.page_type,
        scheme_name=scheme_name
        or source.scheme_name
        or source.name
        or str(document.get("scheme_name") or source.source_id),
        fetched_at=str(document.get("fetched_at") or ""),
        content_sha256=str(document.get("content_sha256") or ""),
        max_tokens=int(chunk_cfg.get("max_tokens", 300)),
        overlap_tokens=int(chunk_cfg.get("overlap_tokens", 40)),
        min_chunk_chars=int(chunk_cfg.get("min_chunk_chars", 40)),
    )


def drafts_to_chunks(drafts: list[FactDraft], ctx: SourceContext) -> list[dict[str, Any]]:
    """Convert extracted drafts into validated, deterministic ChunkRecords."""
    records: list[dict[str, Any]] = []
    seen_drafts: set[tuple[str, str, str]] = set()
    seen_ids: set[str] = set()

    for draft in drafts:
        value = normalize_ws(draft.value)
        if not value:
            continue
        dedupe_key = (draft.fact_label, draft.display_label.lower(), value.lower())
        if dedupe_key in seen_drafts:
            continue
        seen_drafts.add(dedupe_key)

        # For section narratives, the part body is a better offset probe than
        # the constructed "Label: value" text.
        built = split_long_chunk(
            ctx.scheme_name,
            draft.display_label,
            value,
            ctx.max_tokens,
            ctx.overlap_tokens,
        )
        fallback_span = find_char_span(ctx.source_text, draft.probe or value)
        for text, body_part in built:
            if len(text) < ctx.min_chunk_chars:
                continue
            chunk_id = make_chunk_id(ctx.source_url, draft.section, draft.fact_label, text)
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            char_start, char_end = find_char_span(ctx.source_text, body_part)
            if char_start == 0 and char_end == 0:
                char_start, char_end = fallback_span
            record = ChunkRecord(
                chunk_id=chunk_id,
                source_id=ctx.source.source_id,
                source_url=ctx.source_url,
                page_type=ctx.page_type,
                scheme_name=ctx.scheme_name,
                section=draft.section,
                fact_label=draft.fact_label,
                text=text,
                token_count=estimate_tokens(text),
                char_start=char_start,
                char_end=char_end,
                fetched_at=ctx.fetched_at,
                content_sha256=ctx.content_sha256,
            )
            records.append(record.model_dump())
    return records


# ---------------------------------------------------------------------------
# Heading-recursive fallback
# ---------------------------------------------------------------------------


def looks_like_heading(line: str) -> bool:
    s = normalize_ws(line)
    if not s or len(s) < 3 or len(s) > 80:
        return False
    if s.startswith("|") or any(sym in s for sym in ("₹", "%", "|")):
        return False
    if s.endswith((".", ":", ";", ",", "?", "!")):
        return False
    low = s.lower()
    if any(low == hint or low.startswith(f"{hint} ") or low.startswith(f"{hint}:") for hint in HEADING_HINTS):
        return True
    if not any(ch.isalpha() for ch in s):
        return False
    words = s.split()
    if len(words) > 8:
        return False
    alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
    if not alpha_words:
        return False
    cap = sum(1 for w in alpha_words if w[0].isupper() or w.isupper())
    return cap >= max(1, len(alpha_words) - 1) and not any(ch.isdigit() for ch in s)


def chunk_heading_recursive(
    source: Source,
    document: dict[str, Any],
    cfg: dict[str, Any],
    source_text: str | None = None,
) -> list[dict[str, Any]]:
    """Fallback chunker: group lines under headings, then split with overlap."""
    if source_text is None:
        text_path = document.get("extracted_text_path")
        path = resolve_path(text_path) if text_path else (
            resolve_path(cfg["paths"]["phase1_dir"]) / "extracted_text" / f"{source.source_id}.txt"
        )
        source_text = path.read_text(encoding="utf-8") if path.exists() else ""
    ctx = _build_context(source, document, cfg, source_text)
    if not normalize_ws(source_text):
        return []

    sections: list[tuple[str, list[str], int, int]] = []
    cur_heading = "Overview"
    cur_lines: list[str] = []
    cur_start: int | None = None
    cur_end = 0
    offset = 0

    for raw_line in source_text.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        start, end = offset, offset + len(line)
        offset += len(raw_line)
        s = normalize_ws(line)
        if not s:
            continue
        if looks_like_heading(s):
            if cur_lines:
                sections.append((cur_heading, cur_lines, cur_start or 0, cur_end))
                cur_lines = []
                cur_start = None
            cur_heading = s
            if cur_start is None:
                cur_start = start
            cur_end = end
        else:
            if cur_start is None:
                cur_start = start
            cur_lines.append(s)
            cur_end = end
    if cur_lines:
        sections.append((cur_heading, cur_lines, cur_start or 0, cur_end))
    if not sections:
        sections = [("Overview", [normalize_ws(source_text)], 0, len(source_text))]

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for heading, lines, sec_start, sec_end in sections:
        body = normalize_ws(" ".join(lines))
        if not body:
            continue
        built = split_long_chunk(
            ctx.scheme_name,
            heading,
            body,
            ctx.max_tokens,
            ctx.overlap_tokens,
        )
        for text, _part in built:
            if len(text) < ctx.min_chunk_chars:
                continue
            chunk_id = make_chunk_id(ctx.source_url, heading, "fallback", text)
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            record = ChunkRecord(
                chunk_id=chunk_id,
                source_id=source.source_id,
                source_url=ctx.source_url,
                page_type=ctx.page_type,
                scheme_name=ctx.scheme_name,
                section=heading,
                fact_label="fallback",
                text=text,
                token_count=estimate_tokens(text),
                char_start=sec_start,
                char_end=sec_end,
                fetched_at=ctx.fetched_at,
                content_sha256=ctx.content_sha256,
            )
            records.append(record.model_dump())
    return records


# ---------------------------------------------------------------------------
# Source/page orchestration
# ---------------------------------------------------------------------------


def _select_scheme_name(source: Source, soup: BeautifulSoup, document: dict[str, Any]) -> str:
    if source.scheme_name:
        return source.scheme_name
    if source.name:
        return source.name
    h1 = soup.find("h1")
    if h1 is not None and _text(h1):
        return _text(h1)
    return str(document.get("scheme_name") or source.source_id)


def chunk_source(
    source: Source,
    document: dict[str, Any],
    cfg: dict[str, Any],
    *,
    strategy: str | None = None,
) -> list[dict[str, Any]]:
    """Chunk one Phase 1 source from its saved raw HTML/extracted text."""
    chunk_cfg = cfg.get("chunking", {})
    active_strategy = strategy or str(chunk_cfg.get("strategy", "structure_aware_fact"))
    fallback_strategy = str(chunk_cfg.get("fallback_strategy", "heading_recursive"))
    if fallback_strategy != "heading_recursive":
        raise ValueError(
            f"Unsupported chunking.fallback_strategy '{fallback_strategy}' "
            "(only 'heading_recursive' is implemented)"
        )
    if active_strategy not in {"structure_aware_fact", "heading_recursive"}:
        raise ValueError(
            f"Unsupported chunking.strategy '{active_strategy}' "
            "(use 'structure_aware_fact' or 'heading_recursive')"
        )

    raw_path_value = document.get("raw_html_path") or (
        f"{cfg['paths']['phase1_dir']}/raw_html/{source.source_id}.html"
    )
    raw_path = resolve_path(raw_path_value)
    if not raw_path.exists():
        logger.warning("Missing raw HTML for %s: %s", source.source_id, raw_path)
        return []
    raw_html = raw_path.read_text(encoding="utf-8")

    text_path_value = document.get("extracted_text_path") or (
        f"{cfg['paths']['phase1_dir']}/extracted_text/{source.source_id}.txt"
    )
    text_path = resolve_path(text_path_value)
    source_text = text_path.read_text(encoding="utf-8") if text_path.exists() else ""

    if active_strategy == "heading_recursive":
        return chunk_heading_recursive(source, document, cfg, source_text)

    soup = parse_html(raw_html)
    scheme_name = _select_scheme_name(source, soup, document)
    drafts = extract_structured_drafts(soup, source)
    if source.page_type == "scheme":
        manager_match = re.search(
            r"([A-Z][A-Za-z .'’-]+?) is the Current Fund Manager of ",
            source_text,
        )
        if manager_match:
            manager_name = normalize_ws(manager_match.group(1))
            drafts.append(
                FactDraft(
                    section="Fund management",
                    fact_label="fund_manager",
                    display_label="Fund manager",
                    value=manager_name,
                    probe=f"{manager_name} is the Current Fund Manager",
                )
            )
    ctx = _build_context(
        source,
        document,
        cfg,
        source_text,
        scheme_name=scheme_name,
    )
    chunks = drafts_to_chunks(drafts, ctx)
    if len(chunks) < 2:
        logger.warning(
            "Structure extraction yielded %d chunk(s) for %s; using %s fallback",
            len(chunks),
            source.source_id,
            fallback_strategy,
        )
        fallback_chunks = chunk_heading_recursive(source, document, cfg, source_text)
        if fallback_chunks:
            return fallback_chunks
    return chunks


def load_documents(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Read successful Phase 1 document records keyed by source_id."""
    docs_path = resolve_path(cfg["paths"]["phase1_dir"]) / "documents.jsonl"
    docs: dict[str, dict[str, Any]] = {}
    if not docs_path.exists():
        return docs
    for line in docs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("status") == "ok" and record.get("source_id"):
            docs[str(record["source_id"])] = record
    return docs


def _read_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _write_manifest(
    cfg: dict[str, Any],
    chunks: list[dict[str, Any]],
    source_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    data_dir = resolve_path(cfg["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    manifest = _read_manifest(manifest_path)

    processed = sum(1 for s in source_stats if s["chunk_count"] > 0)
    source_count = len(source_stats)
    if source_count > 0 and processed == source_count:
        status = "ok"
    elif processed > 0:
        status = "partial"
    else:
        status = "failed"
    timestamp = now_iso()
    manifest["last_run"] = {"phase": "chunking", "timestamp": timestamp, "status": status}
    manifest["chunking"] = {
        "status": status,
        "timestamp": timestamp,
        "strategy": cfg.get("chunking", {}).get("strategy", "structure_aware_fact"),
        "fallback_strategy": cfg.get("chunking", {}).get("fallback_strategy", "heading_recursive"),
        "source_count": source_count,
        "processed_count": processed,
        "chunk_count": len(chunks),
        "sources": source_stats,
        "outputs": {
            "chunks": str((resolve_path(cfg["paths"]["phase2_dir"]) / "chunks.jsonl").relative_to(ROOT)),
            "preview": str((resolve_path(cfg["paths"]["phase2_dir"]) / "chunks_preview.md").relative_to(ROOT)),
        },
        "config_snapshot": copy.deepcopy(cfg.get("chunking", {})),
    }
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(manifest_path)
    return manifest


def write_preview(
    chunks: list[dict[str, Any]],
    sources: list[Source],
    preview_path: Path,
) -> None:
    """Write a human-readable preview grouped by source."""
    by_source: dict[str, list[dict[str, Any]]] = {}
    for chunk in chunks:
        by_source.setdefault(chunk["source_id"], []).append(chunk)

    lines: list[str] = [
        "# Phase 2 — Chunk Preview",
        "",
        f"Total chunks: **{len(chunks)}** across **{len(by_source)}** sources.",
        "",
        "Chunks are grouped by source page. Each entry shows the deterministic chunk ID,",
        "section, fact label, approximate token count, source character offsets, and full text.",
        "",
    ]
    ordered_sources = list(sources)
    known_ids = {src.source_id for src in ordered_sources}
    for source_id in by_source:
        if source_id not in known_ids:
            ordered_sources.append(
                Source(
                    source_id=source_id,
                    page_type=by_source[source_id][0].get("page_type", "unknown"),
                    url=by_source[source_id][0].get("source_url", ""),
                    scheme_name=by_source[source_id][0].get("scheme_name", source_id),
                )
            )
    for src in ordered_sources:
        source_chunks = by_source.get(src.source_id, [])
        if not source_chunks:
            continue
        lines.append(f"## {src.display_name()} (`{src.source_id}`)")
        lines.append("")
        lines.append(f"- **Source URL:** {source_chunks[0]['source_url']}")
        lines.append(f"- **Page type:** {source_chunks[0]['page_type']}")
        lines.append(f"- **Fetched at:** {source_chunks[0]['fetched_at']}")
        lines.append(f"- **Chunks:** {len(source_chunks)}")
        lines.append("")
        for chunk in source_chunks:
            lines.append(
                f"### `{chunk['chunk_id']}` — {chunk['section']} (`{chunk['fact_label']}`)"
            )
            lines.append("")
            lines.append(
                f"- **Tokens (approx):** {chunk['token_count']} · "
                f"**Source chars:** {chunk['char_start']}–{chunk['char_end']}"
            )
            lines.append("")
            lines.append(f"> {chunk['text']}")
            lines.append("")
    preview_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def run_chunking(
    cfg: dict[str, Any] | None = None,
    sources: list[Source] | None = None,
    documents: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Run Phase 2 (Data Chunking) over all allowlisted sources."""
    cfg = cfg or load_config()
    sources = sources or load_sources(cfg)
    docs = documents if documents is not None else load_documents(cfg)
    phase2_dir = resolve_path(cfg["paths"]["phase2_dir"])
    phase2_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Starting Phase 2 data chunking for %d sources (strategy=%s)",
        len(sources),
        cfg.get("chunking", {}).get("strategy", "structure_aware_fact"),
    )

    all_chunks: list[dict[str, Any]] = []
    source_stats: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for source in sources:
        document = docs.get(source.source_id)
        if not document:
            logger.warning("No successful Phase 1 document record for %s", source.source_id)
            source_stats.append(
                {
                    "source_id": source.source_id,
                    "scheme_name": source.display_name(),
                    "page_type": source.page_type,
                    "source_url": source.url,
                    "chunk_count": 0,
                    "status": "missing_phase1_document",
                }
            )
            continue
        source_chunks = chunk_source(source, document, cfg)
        deduped: list[dict[str, Any]] = []
        for chunk in source_chunks:
            if chunk["chunk_id"] in seen_ids:
                logger.warning(
                    "Skipping duplicate chunk_id %s from %s",
                    chunk["chunk_id"],
                    source.source_id,
                )
                continue
            seen_ids.add(chunk["chunk_id"])
            deduped.append(chunk)
        all_chunks.extend(deduped)
        source_stats.append(
            {
                "source_id": source.source_id,
                "scheme_name": deduped[0]["scheme_name"] if deduped else source.display_name(),
                "page_type": source.page_type,
                "source_url": source.url,
                "chunk_count": len(deduped),
                "status": "ok" if deduped else "empty",
                "fallback_used": bool(deduped and deduped[0].get("fact_label") == "fallback"),
            }
        )
        logger.info(
            "Chunked %s: %d chunks (%s)",
            source.source_id,
            len(deduped),
            source.page_type,
        )

    chunks_path = phase2_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as fh:
        for chunk in all_chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    write_preview(all_chunks, sources, phase2_dir / "chunks_preview.md")
    manifest = _write_manifest(cfg, all_chunks, source_stats)

    logger.info(
        "Phase 2 complete: %d chunks from %d/%d sources (status=%s)",
        len(all_chunks),
        sum(1 for s in source_stats if s["chunk_count"] > 0),
        len(sources),
        manifest["chunking"]["status"],
    )
    return all_chunks

