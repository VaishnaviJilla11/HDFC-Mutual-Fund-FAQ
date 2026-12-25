"""Tests for Phase 1 configuration and text extraction helpers."""

from __future__ import annotations

from groww_faq.config import approved_urls, load_config, load_sources
from groww_faq.ingestion.fetcher import extract_clean_text, extract_title


EXPECTED_URLS = {
    "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
    "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
    "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
    "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
    "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
}


def test_allowlist_has_exactly_five_official_pages():
    cfg = load_config()
    sources = load_sources(cfg)
    assert len(sources) == 5
    assert approved_urls(sources) == EXPECTED_URLS
    assert all(s.url.startswith("https://groww.in/") for s in sources)
    assert len({s.source_id for s in sources}) == 5


def test_no_internal_link_following_configured():
    cfg = load_config()
    assert cfg["sources"]["follow_internal_links"] is False


def test_extract_clean_text_drops_scripts_and_keeps_facts():
    html = """
    <html>
      <head><title>HDFC Large Cap Fund Direct Growth</title></head>
      <body>
        <nav>Home Mutual Funds</nav>
        <main>
          <h1>HDFC Large Cap Fund Direct Growth</h1>
          <p>Expense ratio: 1.00%</p>
          <p>Exit load: 1% if redeemed within 1 year.</p>
        </main>
        <script>window.secret = "should not appear";</script>
      </body>
    </html>
    """
    text = extract_clean_text(html)
    assert "Expense ratio" in text
    assert "Exit load" in text
    assert "should not appear" not in text
    assert extract_title(html) == "HDFC Large Cap Fund Direct Growth"
