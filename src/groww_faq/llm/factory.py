"""LLM provider factory (Phase 6).

Resolves the active provider/model/API key from ``config/config.yaml`` + ``.env``
and lazily imports only the selected provider adapter, so missing optional SDKs
never break the default path.
"""

from __future__ import annotations

import importlib
from typing import Any

from groww_faq.config import load_config
from groww_faq.llm.base import LLMProvider, LLMProviderError

# Provider name -> (module path, class name). Modules are imported on demand.
PROVIDER_SPECS: dict[str, tuple[str, str]] = {
    "groq": ("groww_faq.llm.groq_provider", "GroqProvider"),
    "gemini": ("groww_faq.llm.gemini_provider", "GeminiProvider"),
    "openai": ("groww_faq.llm.openai_provider", "OpenAIProvider"),
    "anthropic": ("groww_faq.llm.anthropic_provider", "AnthropicProvider"),
    "mistral": ("groww_faq.llm.mistral_provider", "MistralProvider"),
}


def create_provider(
    cfg: dict[str, Any] | None = None,
    provider: str | None = None,
) -> LLMProvider:
    """Create the configured LLM provider instance.

    Raises a clear ``RuntimeError``/``ValueError`` when the provider, model ID,
    or API key is missing, or ``LLMProviderError`` when the selected provider's
    SDK is unavailable.
    """
    cfg = cfg if cfg is not None else load_config()
    # Imported lazily so provider adapters are only loaded when selected.
    from groww_faq.config import get_llm_settings

    settings = get_llm_settings(cfg, provider)
    active = settings["provider"]
    if active not in PROVIDER_SPECS:
        raise ValueError(
            f"Unknown LLM provider '{active}'. Available adapters: "
            f"{sorted(PROVIDER_SPECS)}"
        )
    module_name, class_name = PROVIDER_SPECS[active]
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:  # defensive; adapter modules have no heavy imports
        raise LLMProviderError(
            f"Could not import adapter for provider '{active}': {exc}"
        ) from exc
    provider_cls = getattr(module, class_name)
    return provider_cls(model=settings["model"], api_key=settings["api_key"])


# Common aliases.
get_provider = create_provider
build_provider = create_provider
