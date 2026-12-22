from pydantic import SecretStr

from app.core.config import Settings
from app.finops.registry import ProviderName
from app.providers.base import BaseLLMProvider
from app.providers.mock import MockProvider
from app.providers.openai_compat import (
    GeminiProvider,
    GroqProvider,
    OpenAIProvider,
    OpenRouterProvider,
    ZaiProvider,
)

_PROVIDER_KEY_ATTR: dict[ProviderName, str] = {
    "openrouter": "openrouter_api_key",
    "groq": "groq_api_key",
    "zai": "zai_api_key",
    "openai": "openai_api_key",
    "gemini": "gemini_api_key",
}


def build_provider(
    provider_name: ProviderName,
    settings: Settings,
) -> BaseLLMProvider:
    if settings.provider_mode == "mock":
        return MockProvider(provider_name="mock")

    attr_name = _PROVIDER_KEY_ATTR[provider_name]
    secret: SecretStr | None = getattr(settings, attr_name)
    if not settings.has_valid_key(secret):
        raise ValueError(
            f"Clé API absente ou invalide pour provider='{provider_name}' "
            f"(variable {attr_name.upper()})."
        )
    api_key = secret.get_secret_value()  # type: ignore[union-attr]
    timeout = settings.llm_timeout_seconds

    if provider_name == "openrouter":
        return OpenRouterProvider(api_key=api_key, timeout_seconds=timeout)
    if provider_name == "openai":
        return OpenAIProvider(api_key=api_key, timeout_seconds=timeout)
    if provider_name == "gemini":
        return GeminiProvider(api_key=api_key, timeout_seconds=timeout)
    if provider_name == "groq":
        return GroqProvider(api_key=api_key, timeout_seconds=timeout)
    return ZaiProvider(api_key=api_key, timeout_seconds=timeout)
