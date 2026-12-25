"""Shared LLM provider interface and result object (Phase 6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider cannot be loaded or a request fails."""


# Alias for callers that prefer a shorter name.
LLMError = LLMProviderError


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    latency_ms: int
    usage: dict[str, Any] | None = field(default=None)


@runtime_checkable
class LLMProvider(Protocol):
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> LLMResult: ...


def usage_to_dict(usage: Any) -> dict[str, Any] | None:
    """Best-effort conversion of SDK usage objects to a JSON-safe dict."""
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage
    model_dump = getattr(usage, "model_dump", None)
    if callable(model_dump):
        try:
            data = model_dump()
            return data if isinstance(data, dict) else None
        except Exception:  # noqa: BLE001 - optional metadata
            pass
    try:
        return dict(usage)
    except Exception:  # noqa: BLE001 - optional metadata
        return None
