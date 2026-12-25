"""OpenAI provider adapter (optional Phase 6 provider)."""

from __future__ import annotations

import time
from typing import Any

from groww_faq.llm.base import LLMProviderError, LLMResult, usage_to_dict


class OpenAIProvider:
    provider = "openai"

    def __init__(self, model: str, api_key: str, client: Any | None = None):
        self.model = model
        self.api_key = api_key
        if client is not None:
            self.client = client
            return
        try:
            from openai import OpenAI
        except ImportError as exc:  # optional dependency
            raise LLMProviderError(
                "The 'openai' package is required for the OpenAI provider. "
                "Install it with: pip install openai"
            ) from exc
        self.client = OpenAI(api_key=api_key)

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
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                max_tokens=max_output_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
        except Exception as exc:  # noqa: BLE001 - SDK-specific errors
            raise LLMProviderError(f"OpenAI request failed: {exc}") from exc

        try:
            text = response.choices[0].message.content or ""
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMProviderError(
                "OpenAI returned an unexpected response shape"
            ) from exc

        return LLMResult(
            text=str(text),
            provider=self.provider,
            model=self.model,
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage=usage_to_dict(getattr(response, "usage", None)),
        )
