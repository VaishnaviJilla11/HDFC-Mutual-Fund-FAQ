"""Phase 1 — Data Loading.

Fetches ONLY the allowlisted public Groww pages and persists:

- raw HTML:        data/phase1_loading/raw_html/<source_id>.html
- extracted text:  data/phase1_loading/extracted_text/<source_id>.txt
- source records:  data/phase1_loading/documents.jsonl
- source registry: data/sources.csv
- run manifest:    data/manifest.json

The fetcher never extracts or follows links found inside the fetched pages.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import trafilatura
from bs4 import BeautifulSoup, NavigableString

from groww_faq.config import (
    ROOT,
    Source,
    load_config,
    load_sources,
    resolve_path,
)
from groww_faq.logging_utils import get_logger, sanitize_url

logger = get_logger(__name__)

OFFICIAL_HOST = "groww.in"
# Greedy article extractors (e.g. trafilatura) drop Groww's fund-details blocks.
# These DOM class prefixes are site chrome that can be safely removed instead.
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
CSV_FIELDS = [
    "source_id",
    "page_type",
    "scheme_name",
    "url",
    "role",
    "fetched_at",
    "http_status",
    "status",
    "content_sha256",
]


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_official_host(host: str | None) -> bool:
    host = (host or "").lower()
    return host == OFFICIAL_HOST or host.endswith(f".{OFFICIAL_HOST}")


def extract_title(raw_html: str) -> str:
    soup = BeautifulSoup(raw_html, "html.parser")
    if soup.title and soup.title.string:
        return soup.title.string.strip()
    h1 = soup.find("h1")
    return h1.get_text(" ", strip=True) if h1 else ""


def _is_noise_element(el) -> bool:
    classes = el.get("class") or []
    return any(
        cls.lower().startswith(NOISE_CLASS_PREFIXES)
        for cls in classes
    )


def _tables_to_pipe_rows(soup: BeautifulSoup) -> None:
    """Render HTML tables as pipe-delimited rows before extracting text."""
    for table in reversed(soup.find_all("table")):
        rows: list[str] = []
        for tr in table.find_all("tr"):
            cells = [
                " ".join(cell.get_text(" ", strip=True).split())
                for cell in tr.find_all(["th", "td"], recursive=False)
            ]
            if any(cells):
                rows.append("| " + " | ".join(cells) + " |")
        table.replace_with(NavigableString("\n" + "\n".join(rows) + "\n"))


def extract_clean_text(raw_html: str) -> str:
    """Extract readable page text with facts and tables preserved.

    Groww scheme pages keep key facts (expense ratio, exit load, minimum SIP,
    AUM, benchmark) in labelled blocks outside the article text that greedy
    extractors like trafilatura drop. We therefore clean the DOM but keep all
    visible content, remove site chrome, and preserve table rows. Trafilatura
    is kept only as a fallback if DOM text extraction yields nothing.
    """
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(STRIP_TAGS):
        tag.decompose()
    for el in list(soup.find_all(True)):
        if el.attrs is not None and _is_noise_element(el):
            el.decompose()

    _tables_to_pipe_rows(soup)

    root = soup.body or soup
    lines = [line.strip() for line in root.get_text("\n", strip=True).splitlines()]
    text = "\n".join(line for line in lines if line)

    if not text.strip():
        text = (
            trafilatura.extract(
                raw_html,
                include_tables=True,
                include_links=False,
                include_formatting=False,
            )
            or ""
        )

    return text


def _request_with_retries(url: str, cfg: dict[str, Any]) -> httpx.Response:
    source_cfg = cfg["sources"]
    last_error: Exception | None = None
    max_attempts = int(source_cfg["max_retries"]) + 1

    for attempt in range(max_attempts):
        try:
            response = httpx.get(
                url,
                timeout=float(source_cfg["request_timeout_seconds"]),
                follow_redirects=True,
                headers={"User-Agent": source_cfg["user_agent"]},
            )
            response.raise_for_status()
            for hop in [*response.history, response]:
                if not _is_official_host(hop.url.host):
                    raise ValueError(
                        f"Refused off-domain redirect to {sanitize_url(str(hop.url))}"
                    )
            return response
        except Exception as exc:  # noqa: BLE001 - handled by retry loop
            last_error = exc
            logger.warning(
                "Fetch attempt %d/%d failed for %s: %s",
                attempt + 1,
                max_attempts,
                sanitize_url(url),
                exc,
            )
            if attempt < max_attempts - 1:
                time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Failed to fetch {sanitize_url(url)}: {last_error}")


def _base_record(src: Source) -> dict[str, Any]:
    return {
        "source_id": src.source_id,
        "page_type": src.page_type,
        "scheme_name": src.display_name(),
        "url": src.url,
        "role": "scraped",
    }


def fetch_source(src: Source, cfg: dict[str, Any]) -> dict[str, Any]:
    """Fetch, extract, and persist a single allowlisted source."""
    p1_dir = resolve_path(cfg["paths"]["phase1_dir"])
    raw_path = p1_dir / "raw_html" / f"{src.source_id}.html"
    text_path = p1_dir / "extracted_text" / f"{src.source_id}.txt"

    record = _base_record(src)
    try:
        response = _request_with_retries(src.url, cfg)
        raw_html = response.text
        if not raw_html.strip():
            raise ValueError("Empty HTTP response body")

        text = extract_clean_text(raw_html)
        if not text:
            raise ValueError("Empty extracted text")
        title = extract_title(raw_html)

        raw_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(raw_html, encoding="utf-8")
        text_path.write_text(text + "\n", encoding="utf-8")

        record.update(
            {
                "title": title,
                "fetched_at": _now_iso(),
                "http_status": response.status_code,
                "content_sha256": _sha256_text(text),
                "char_count": len(text),
                "raw_html_path": str(raw_path.relative_to(ROOT)),
                "extracted_text_path": str(text_path.relative_to(ROOT)),
                "status": "ok",
            }
        )
        logger.info(
            "Loaded %s (%d chars, HTTP %d)",
            src.source_id,
            len(text),
            response.status_code,
        )
    except Exception as exc:  # noqa: BLE001 - recorded per source
        # Remove stale artifacts from an earlier run so status is truthful.
        for stale in (raw_path, text_path):
            try:
                stale.unlink()
            except FileNotFoundError:
                pass
        record.update(
            {
                "fetched_at": _now_iso(),
                "http_status": getattr(exc, "response", None).status_code
                if getattr(exc, "response", None) is not None
                else None,
                "content_sha256": "",
                "char_count": 0,
                "status": "failed",
                "error": str(exc),
            }
        )
        logger.error("Failed to load %s: %s", src.source_id, exc)

    return record


def _write_documents(records: list[dict[str, Any]], p1_dir: Path) -> None:
    p1_dir.mkdir(parents=True, exist_ok=True)
    with (p1_dir / "documents.jsonl").open("w", encoding="utf-8") as fh:
        for record in records:
            if record.get("status") != "ok":
                continue
            public_record = {k: v for k, v in record.items() if k != "role"}
            fh.write(json.dumps(public_record, ensure_ascii=False) + "\n")


def _write_sources_csv(records: list[dict[str, Any]], cfg: dict[str, Any]) -> Path:
    data_dir = resolve_path(cfg["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "sources.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "source_id": record.get("source_id", ""),
                    "page_type": record.get("page_type", ""),
                    "scheme_name": record.get("scheme_name", ""),
                    "url": record.get("url", ""),
                    "role": record.get("role", "scraped"),
                    "fetched_at": record.get("fetched_at", ""),
                    "http_status": record.get("http_status") or "",
                    "status": record.get("status", ""),
                    "content_sha256": record.get("content_sha256", ""),
                }
            )
    return csv_path


def _read_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _update_manifest(records: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    data_dir = resolve_path(cfg["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    manifest = _read_manifest(manifest_path)

    ok_count = sum(1 for r in records if r.get("status") == "ok")
    failed_count = len(records) - ok_count
    if ok_count == len(records) and records:
        status = "ok"
    elif ok_count > 0:
        status = "partial"
    else:
        status = "failed"

    now = _now_iso()
    manifest["last_run"] = {"phase": "loading", "timestamp": now, "status": status}
    manifest["loading"] = {
        "status": status,
        "timestamp": now,
        "source_count": len(records),
        "ok_count": ok_count,
        "failed_count": failed_count,
        "sources": [
            {
                "source_id": r.get("source_id"),
                "url": r.get("url"),
                "status": r.get("status"),
                "http_status": r.get("http_status"),
                "char_count": r.get("char_count", 0),
                "content_sha256": r.get("content_sha256", ""),
                "raw_html_path": r.get("raw_html_path", ""),
                "extracted_text_path": r.get("extracted_text_path", ""),
                **({"error": r["error"]} if r.get("error") else {}),
            }
            for r in records
        ],
        "config_snapshot": copy.deepcopy(cfg),
    }

    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(manifest_path)
    return manifest


def run_loading(
    cfg: dict[str, Any] | None = None,
    sources: list[Source] | None = None,
) -> list[dict[str, Any]]:
    """Run Phase 1 (Data Loading) for all allowlisted sources."""
    cfg = cfg or load_config()
    sources = sources or load_sources(cfg)

    if cfg["sources"].get("follow_internal_links", False):
        logger.warning("follow_internal_links ignored: this pipeline never follows page links")

    logger.info("Starting Phase 1 data loading for %d allowlisted sources", len(sources))
    records = [fetch_source(src, cfg) for src in sources]

    p1_dir = resolve_path(cfg["paths"]["phase1_dir"])
    _write_documents(records, p1_dir)
    _write_sources_csv(records, cfg)
    manifest = _update_manifest(records, cfg)

    loading = manifest["loading"]
    logger.info(
        "Phase 1 complete: %d/%d sources loaded (status=%s)",
        loading["ok_count"],
        loading["source_count"],
        loading["status"],
    )
    return records
