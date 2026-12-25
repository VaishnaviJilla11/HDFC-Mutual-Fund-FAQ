"""Mistral AI provider adapter (optional Phase 6 provider)."""

from __future__ import annotations

import time
from typing import Any

from groww_faq.llm.base import LLMProviderError, LLMResult, usage_to_dict


class MistralProvider:
    provider = "mistral"

    def __init__(self, model: str, api_key: str, client: Any | None = None):
        self.model = model
        self.api_key = api_key
        if client is not None:
            self.client = client
            return
        try:
            from mistralai import Mistral
        except ImportError as exc:  # optional dependency
            try:
                from mistralai.client import Mistral  # type: ignore[no-redef]
            except ImportError:
                raise LLMProviderError(
                    "The 'mistralai' package is required for the Mistral provider. "
                    "Install it with: pip install mistralai"
                ) from exc
        self.client = Mistral(api_key=api_key)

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
            response = self.client.chat.complete(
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
            raise LLMProviderError(f"Mistral request failed: {exc}") from exc

        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMProviderError(
                "Mistral returned an unexpected response shape"
            ) from exc
        if isinstance(content, list):
            text = "".join(
                str(chunk.get("text", "") if isinstance(chunk, dict) else getattr(chunk, "text", ""))
                for chunk in content
            )
        else:
            text = str(content or "")

        return LLMResult(
            text=text,
            provider=self.provider,
            model=self.model,
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage=usage_to_dict(getattr(response, "usage", None)),
        )
