"""Minimal logging helpers that keep secrets and PII out of logs."""

from __future__ import annotations

import logging
from urllib.parse import urlsplit, urlunsplit


def get_logger(name: str = "groww_faq") -> logging.Logger:
    """Return a configured logger."""
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    return logger


def sanitize_url(url: str) -> str:
    """Drop query strings, fragments, and credentials before logging a URL."""
    parts = urlsplit(url)
    netloc = parts.hostname or ""
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
