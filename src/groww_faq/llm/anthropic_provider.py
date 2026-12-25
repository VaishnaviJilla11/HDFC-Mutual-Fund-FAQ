"""Anthropic provider adapter (optional Phase 6 provider)."""

from __future__ import annotations

import time
from typing import Any

from groww_faq.llm.base import LLMProviderError, LLMResult, usage_to_dict


def _extract_text(response: Any) -> str:
    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content
    chunks: list[str] = []
    for block in content or []:
        value = getattr(block, "text", None)
        if isinstance(value, str):
            chunks.append(value)
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            chunks.append(block["text"])
    return "".join(chunks)


class AnthropicProvider:
    provider = "anthropic"

    def __init__(self, model: str, api_key: str, client: Any | None = None):
        self.model = model
        self.api_key = api_key
        if client is not None:
            self.client = client
            return
        try:
            from anthropic import Anthropic
        except ImportError as exc:  # optional dependency
            raise LLMProviderError(
                "The 'anthropic' package is required for the Anthropic provider. "
                "Install it with: pip install anthropic"
            ) from exc
        self.client = Anthropic(api_key=api_key)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> LLMResult:
        started = time.perf_counter()
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_output_tokens,
                temperature=temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
        except Exception as exc:  # noqa: BLE001 - SDK-specific errors
            raise LLMProviderError(f"Anthropic request failed: {exc}") from exc

        return LLMResult(
            text=_extract_text(response),
            provider=self.provider,
            model=self.model,
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage=usage_to_dict(getattr(response, "usage", None)),
        )
