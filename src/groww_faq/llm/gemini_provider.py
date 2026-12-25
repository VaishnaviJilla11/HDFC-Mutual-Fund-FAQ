"""Google Gemini provider adapter (optional Phase 6 provider)."""

from __future__ import annotations

import time
from typing import Any

from groww_faq.llm.base import LLMProviderError, LLMResult, usage_to_dict


def _extract_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if isinstance(text, str) and text:
        return text
    parts: list[str] = []
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            value = getattr(part, "text", None)
            if isinstance(value, str):
                parts.append(value)
    return "".join(parts)


class GeminiProvider:
    provider = "gemini"

    def __init__(self, model: str, api_key: str, client: Any | None = None):
        self.model = model
        self.api_key = api_key
        self._genai: Any = None
        if client is not None:
            self.client = client
            return
        try:
            import google.generativeai as genai
        except ImportError as exc:  # optional dependency
            raise LLMProviderError(
                "The 'google-generativeai' package is required for the Gemini "
                "provider. Install it with: pip install google-generativeai"
            ) from exc
        genai.configure(api_key=api_key)
        self._genai = genai
        self.client = None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> LLMResult:
        started = time.perf_counter()
        generation_config: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "response_mime_type": "application/json",
        }
        try:
            if self.client is not None:
                response = self.client.generate_content(
                    user_prompt,
                    generation_config=generation_config,
                    system_instruction=system_prompt,
                )
            else:
                model = self._genai.GenerativeModel(
                    self.model, system_instruction=system_prompt
                )
                response = model.generate_content(
                    user_prompt, generation_config=generation_config
                )
        except Exception as exc:  # noqa: BLE001 - SDK-specific errors
            raise LLMProviderError(f"Gemini request failed: {exc}") from exc

        usage = usage_to_dict(getattr(response, "usage_metadata", None))
        return LLMResult(
            text=_extract_text(response),
            provider=self.provider,
            model=self.model,
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage=usage,
        )
