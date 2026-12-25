"""Application configuration loading for the Groww Mutual Fund FAQ Assistant.

Loads non-secret settings from ``config/config.yaml`` and the source allowlist
from ``config/sources.yaml``. Secrets and model IDs are read from ``.env`` only
inside :func:`get_llm_settings` so configuration loading never requires an API
key (not needed for ingestion phases).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]

# Load .env if present (never overrides already-exported environment variables).
load_dotenv(ROOT / ".env")


class Source(BaseModel):
    """An approved public source page."""

    model_config = ConfigDict(extra="allow")

    source_id: str
    page_type: str
    url: str
    scheme_name: str | None = None
    name: str | None = None
    category: str | None = None
    aliases: list[str] = Field(default_factory=list)

    def display_name(self) -> str:
        return self.scheme_name or self.name or self.source_id


def resolve_path(path: str | Path) -> Path:
    """Resolve a project-relative path against the repository root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load ``config/config.yaml`` as a plain dictionary."""
    cfg_path = resolve_path(path or "config/config.yaml")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config file {cfg_path} must contain a YAML mapping")
    return data


def load_sources(cfg: dict[str, Any] | None = None) -> list[Source]:
    """Load and validate the allowlisted source pages."""
    cfg = cfg or load_config()
    allowlist_path = resolve_path(cfg["sources"]["allowlist_file"])
    with allowlist_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    entries = raw.get("sources")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Allowlist {allowlist_path} must define a non-empty 'sources' list")

    sources = [Source.model_validate(entry) for entry in entries]

    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    for src in sources:
        if src.source_id in seen_ids:
            raise ValueError(f"Duplicate source_id in allowlist: {src.source_id}")
        if src.url in seen_urls:
            raise ValueError(f"Duplicate URL in allowlist: {src.url}")
        if not src.url.startswith("https://groww.in/"):
            raise ValueError(
                f"Source {src.source_id} must use an official https://groww.in/ URL, got {src.url}"
            )
        seen_ids.add(src.source_id)
        seen_urls.add(src.url)

    return sources


def approved_urls(sources: list[Source] | None = None) -> set[str]:
    """Return the set of URLs approved for retrieval and citation."""
    return {src.url for src in (sources or load_sources())}


def data_path(cfg: dict[str, Any], key: str) -> Path:
    """Return a resolved path from the ``paths`` section of config."""
    return resolve_path(cfg["paths"][key])


def get_llm_settings(
    cfg: dict[str, Any] | None = None,
    provider: str | None = None,
) -> dict[str, str]:
    """Resolve the active LLM provider, model, and API key from config + ``.env``.

    The ``LLM_PROVIDER`` environment variable overrides ``llm.provider`` in
    config.yaml. Model IDs and keys are read from the environment variable names
    configured under ``llm.providers.<provider>``; neither values nor keys are
    hardcoded in source.
    """
    cfg = cfg or load_config()
    active = provider or os.getenv("LLM_PROVIDER") or cfg["llm"]["provider"]
    providers = cfg["llm"].get("providers", {})
    if active not in providers:
        raise ValueError(
            f"Unknown LLM provider '{active}'. Configured providers: {sorted(providers)}"
        )

    names = providers[active]
    model_env = names["model_env_var"]
    key_env = names["api_key_env_var"]
    model = os.getenv(model_env, "").strip()
    api_key = os.getenv(key_env, "").strip()

    if not model:
        raise RuntimeError(f"Missing model ID for provider '{active}': set {model_env} in .env")
    if not api_key:
        raise RuntimeError(f"Missing API key for provider '{active}': set {key_env} in .env")

    return {"provider": active, "model": model, "api_key": api_key}
