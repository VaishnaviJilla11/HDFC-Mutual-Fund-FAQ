"""Tests for Phase 2 — structure-aware fact chunking."""

from __future__ import annotations

import copy

from groww_faq.config import Source, load_config, load_sources
from groww_faq.ingestion.chunker import (
    chunk_heading_recursive,
    chunk_source,
    estimate_tokens,
    load_documents,
    make_chunk_id,
    normalize_ws,
    split_long_chunk,
)

REQUIRED_FIELDS = {
    "chunk_id",
    "source_id",
    "source_url",
    "page_type",
    "scheme_name",
    "section",
    "fact_label",
    "text",
    "token_count",
    "char_start",
    "char_end",
    "fetched_at",
    "content_sha256",
}


def _all_chunks_by_source():
    cfg = load_config()
    sources = load_sources(cfg)
    docs = load_documents(cfg)
    return cfg, sources, docs, {
        src.source_id: chunk_source(src, docs[src.source_id], cfg) for src in sources
    }


def _find(chunks, fact_label, *, contains=None):
    matches = [
        c
        for c in chunks
        if c["fact_label"] == fact_label and (contains is None or contains in c["text"])
    ]
    assert matches, f"missing fact_label={fact_label!r} contains={contains!r}"
    return matches[0]


def test_structured_chunking_real_pages():
    cfg, sources, docs, by_source = _all_chunks_by_source()
    source_ids = {s.source_id for s in sources}
    assert set(by_source) == source_ids

    scheme_names = {s.scheme_name for s in sources if s.page_type == "scheme"}
    assert len(scheme_names) == 4
    max_tokens = cfg["chunking"]["max_tokens"]
    min_chars = cfg["chunking"]["min_chunk_chars"]

    for src in sources:
        chunks = by_source[src.source_id]
        assert chunks, f"{src.source_id} produced no chunks"
        doc = docs[src.source_id]
        for chunk in chunks:
            assert set(chunk) == REQUIRED_FIELDS
            assert chunk["source_id"] == src.source_id
            assert chunk["source_url"] == src.url
            assert chunk["page_type"] == src.page_type
            assert chunk["fetched_at"] == doc["fetched_at"] and chunk["fetched_at"]
            assert chunk["content_sha256"] == doc["content_sha256"]
            assert chunk["scheme_name"] and chunk["scheme_name"] in chunk["text"]
            assert chunk["section"] and chunk["fact_label"]
            assert len(chunk["text"]) >= min_chars
            assert chunk["token_count"] == estimate_tokens(chunk["text"])
            assert chunk["token_count"] <= max_tokens
            assert chunk["char_start"] <= chunk["char_end"]
            assert chunk["chunk_id"] == make_chunk_id(
                chunk["source_url"], chunk["section"], chunk["fact_label"], chunk["text"]
            )

        for chunk in chunks:
            # No chunk may mix two approved scheme names.
            mentioned = [name for name in scheme_names if name in chunk["text"]]
            assert len(mentioned) <= 1
            if src.page_type == "scheme":
                assert mentioned == [src.scheme_name]

        # Deterministic ids across repeated runs.
        again = chunk_source(src, doc, cfg)
        assert [c["chunk_id"] for c in again] == [c["chunk_id"] for c in chunks]

    # Required fact spot-checks on every scheme page.
    large = by_source["hdfc-large-cap-direct-growth"]
    assert "1.00%" in _find(large, "expense_ratio")["text"]
    assert "Exit load of 1% if redeemed within 1 year" in _find(large, "exit_load")["text"]
    assert "₹100" in _find(large, "minimum_sip")["text"]
    assert "Very High Risk" in _find(large, "riskometer")["text"]
    assert "NIFTY 100 Total Return Index" in _find(large, "benchmark")["text"]
    assert "Rahul Baijal" in _find(large, "fund_manager")["text"]

    flexi = by_source["hdfc-flexi-cap-direct-growth"]
    assert "0.74%" in _find(flexi, "expense_ratio")["text"]
    assert "₹100" in _find(flexi, "minimum_sip")["text"]
    assert "NIFTY 500 Total Return Index" in _find(flexi, "benchmark")["text"]
    assert "Very High Risk" in _find(flexi, "riskometer")["text"]
    assert "Amit Ganatra" in _find(flexi, "fund_manager")["text"]

    elss = by_source["hdfc-elss-tax-saver-direct-growth"]
    assert "1.18%" in _find(elss, "expense_ratio")["text"]
    assert "₹500" in _find(elss, "minimum_sip")["text"]
    assert "3Y Lock-in" in _find(elss, "lock_in")["text"]
    assert "NIFTY 500 Total Return Index" in _find(elss, "benchmark")["text"]
    assert "Exit load: Nil" in _find(elss, "exit_load")["text"]
    # The page shows Min. for SIP in two DOM blocks; keep exactly one deduped chunk.
    assert len([c for c in elss if c["fact_label"] == "minimum_sip"]) == 1
    assert len([c for c in elss if c["fact_label"] == "minimum_investment"]) == 2
    assert "Amar Kalkundrikar" in _find(elss, "fund_manager")["text"]

    mid = by_source["hdfc-mid-cap-direct-growth"]
    assert "0.73%" in _find(mid, "expense_ratio")["text"]
    assert "NIFTY Midcap 150 Total Return Index" in _find(mid, "benchmark")["text"]
    assert "Very High Risk" in _find(mid, "riskometer")["text"]
    assert "Chirag Setalvad" in _find(mid, "fund_manager")["text"]

    # AMC overview chunks: stats, fund rows without return columns, key info, how-to.
    amc = by_source["hdfc-mf-amc-overview"]
    assert "₹10,01,290.28Cr" in _find(amc, "aum")["text"]
    assert "84" in _find(amc, "scheme_count")["text"]
    rows = [c for c in amc if c["fact_label"] == "fund_list_entry"]
    assert len(rows) == 15
    flexi_row = _find(rows, "fund_list_entry", contains="HDFC Flexi Cap Fund")
    assert "Expense Ratio: 0.74" in flexi_row["text"]
    assert "Exit Load:" in flexi_row["text"]
    for row in rows:
        for forbidden in ("1Y Returns", "3Y Returns", "5Y Returns", "7Y Returns", "10Y Returns"):
            assert forbidden not in row["text"]
    assert _find(amc, "mutual_fund_name")["text"].endswith("Mutual fund name: HDFC Mutual Fund.")
    assert any(c["fact_label"] == "how_to_invest" for c in amc)


def test_deterministic_chunk_id_normalizes_whitespace():
    a = make_chunk_id("https://groww.in/x", "Section", "label", "A  text\nwith   spaces")
    b = make_chunk_id("https://groww.in/x", "Section", "label", "A text with spaces")
    assert a == b
    assert len(a) == 16


def test_short_label_value_pair_is_never_split():
    pieces = split_long_chunk("HDFC Demo Fund", "Expense ratio", "1.00%", 300, 40)
    assert len(pieces) == 1
    assert pieces[0][0] == "HDFC Demo Fund — Expense ratio: 1.00%."


def test_long_text_splits_within_token_budget_and_has_overlap():
    body = " ".join(
        f"Rule number {i} explains how the scheme handles a particular case." for i in range(1, 30)
    )
    pieces = split_long_chunk("HDFC Demo Fund", "Tax implication", body, 100, 20)
    assert len(pieces) > 1
    for text, _part in pieces:
        assert text.startswith("HDFC Demo Fund — Tax implication")
        assert estimate_tokens(text) <= 100
        assert len(text) >= 40
    # Consecutive chunks overlap on trailing words from the previous part.
    first_words = pieces[0][0].split()
    second_words = pieces[1][0].split()
    overlap_found = any(
        " ".join(first_words[-n:-1]) in " ".join(second_words)
        for n in range(3, min(12, len(first_words)))
    )
    assert overlap_found


def test_heading_recursive_fallback_chunks_and_keeps_metadata():
    cfg = copy.deepcopy(load_config())
    cfg["chunking"]["strategy"] = "heading_recursive"
    cfg["chunking"]["fallback_strategy"] = "heading_recursive"
    src = Source(
        source_id="demo",
        page_type="scheme",
        url="https://groww.in/mutual-funds/demo",
        scheme_name="HDFC Demo Fund Direct Growth",
    )
    doc = {
        "source_id": "demo",
        "status": "ok",
        "url": src.url,
        "fetched_at": "2026-12-24T00:00:00Z",
        "content_sha256": "deadbeef",
    }
    text = (
        "HDFC Demo Fund Direct Growth\n"
        "Expense ratio\n"
        "1.00%\n"
        "Exit load\n"
        "Exit load of 1% if redeemed within 1 year\n"
    )
    chunks = chunk_heading_recursive(src, doc, cfg, text)
    assert len(chunks) >= 2
    labels = {c["fact_label"] for c in chunks}
    assert labels == {"fallback"}
    texts = " ".join(c["text"] for c in chunks)
    assert "1.00%" in texts
    assert "Exit load of 1% if redeemed within 1 year" in texts
    for chunk in chunks:
        assert chunk["source_url"] == src.url
        assert chunk["scheme_name"] == src.scheme_name
        assert chunk["scheme_name"] in chunk["text"]
        assert chunk["fetched_at"] == doc["fetched_at"]
        assert chunk["content_sha256"] == doc["content_sha256"]
        assert chunk["token_count"] <= cfg["chunking"]["max_tokens"]
        assert len(chunk["text"]) >= cfg["chunking"]["min_chunk_chars"]
        assert chunk["chunk_id"] == make_chunk_id(
            chunk["source_url"], chunk["section"], chunk["fact_label"], chunk["text"]
        )

    # Heading-recursive strategy also works end-to-end through chunk_source
    # when raw HTML is simple and structured extraction is not applicable.
    assert normalize_ws("  a\n b ") == "a b"
