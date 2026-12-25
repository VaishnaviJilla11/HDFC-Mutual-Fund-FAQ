"""Groq provider adapter (default Phase 6 LLM provider)."""

from __future__ import annotations

import time
from typing import Any

from groww_faq.llm.base import LLMProviderError, LLMResult, usage_to_dict


def _is_response_format_error(exc: Exception) -> bool:
    text = str(exc).lower()
    needles = (
        "response_format",
        "json mode",
        "json_object",
        "json_validate",
        "json schema",
        "failed_generation",
    )
    return any(needle in text for needle in needles)


class GroqProvider:
    provider = "groq"

    def __init__(self, model: str, api_key: str, client: Any | None = None):
        self.model = model
        self.api_key = api_key
        if client is not None:
            self.client = client
            return
        try:
            from groq import Groq
        except ImportError as exc:  # pragma: no cover - dependency installed in env
            raise LLMProviderError(
                "The 'groq' package is required for the Groq provider. "
                "Install it with: pip install 'groq>=0.9'"
            ) from exc
        self.client = Groq(api_key=api_key)

    def _call(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
        json_mode: bool,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_output_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return self.client.chat.completions.create(**kwargs)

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
            response = self._call(
                system_prompt,
                user_prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                json_mode=True,
            )
        except Exception as exc:  # noqa: BLE001 - SDK-specific errors
            if not _is_response_format_error(exc):
                raise LLMProviderError(f"Groq request failed: {exc}") from exc
            # Some configured models reject response_format/json mode; retry once
            # without it and let the parser extract the JSON object.
            try:
                response = self._call(
                    system_prompt,
                    user_prompt,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    json_mode=False,
                )
            except Exception as retry_exc:  # noqa: BLE001
                raise LLMProviderError(
                    f"Groq request failed without JSON mode: {retry_exc}"
                ) from retry_exc

        try:
            text = response.choices[0].message.content or ""
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMProviderError("Groq returned an unexpected response shape") from exc

        return LLMResult(
            text=str(text),
            provider=self.provider,
            model=self.model,
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage=usage_to_dict(getattr(response, "usage", None)),
        )
