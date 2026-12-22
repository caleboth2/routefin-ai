import time
from typing import Any

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
)
from pydantic import BaseModel

from app.providers.base import (
    ChatMessage,
    LLMProviderError,
    LLMResult,
    estimate_tokens,
    normalize_strict_json_schema,
)

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


class OpenAICompatibleProvider:
    """Adaptateur mutualisé pour toute API compatible OpenAI Chat Completions."""

    provider_name: str = "openai_compat"
    default_base_url: str = "https://api.openai.com/v1"
    max_tokens_param: str = "max_tokens"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        default_headers: dict[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError(f"Clé API manquante pour {self.provider_name}.")
        # max_retries=0 : toute stratégie retry/backoff est centralisée
        # dans routefin-ai (CARD-10) pour maîtriser latence P95 et quotas.
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url or self.default_base_url,
            timeout=timeout_seconds,
            max_retries=0,
            default_headers=default_headers,
            http_client=http_client,
        )

    def _build_extra_body(
        self,
        *,
        response_schema: type[BaseModel] | None,
        fallback_models: list[str] | None,
    ) -> dict[str, Any]:
        return {}

    async def generate(
        self,
        *,
        messages: list[ChatMessage],
        model_id: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_schema: type[BaseModel] | None = None,
        fallback_models: list[str] | None = None,
    ) -> LLMResult:
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [msg.model_dump() for msg in messages],
            "temperature": temperature,
            self.max_tokens_param: max_tokens,
        }
        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_schema.__name__,
                    "strict": True,
                    "schema": normalize_strict_json_schema(response_schema),
                },
            }
        extra_body = self._build_extra_body(
            response_schema=response_schema,
            fallback_models=fallback_models,
        )
        if extra_body:
            payload["extra_body"] = extra_body

        started = time.perf_counter()
        try:
            response = await self._client.chat.completions.create(**payload)
        except APITimeoutError as exc:
            raise LLMProviderError(
                f"Timeout {self.provider_name} sur {model_id}",
                provider=self.provider_name,
                status_code=408,
                retryable=True,
            ) from exc
        except APIConnectionError as exc:
            raise LLMProviderError(
                f"Erreur réseau {self.provider_name} sur {model_id}",
                provider=self.provider_name,
                retryable=True,
            ) from exc
        except APIStatusError as exc:
            origin = None
            if exc.response is not None:
                origin = exc.response.headers.get("x-openrouter-error-origin")
            status = exc.status_code
            raise LLMProviderError(
                f"Erreur HTTP {status} sur {self.provider_name} ({model_id})",
                provider=self.provider_name,
                status_code=status,
                error_origin=origin,
                retryable=status in RETRYABLE_STATUS_CODES,
            ) from exc

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        choice = response.choices[0] if response.choices else None
        content = (choice.message.content or "").strip() if choice else ""
        finish_reason = choice.finish_reason if choice else None

        if not content:
            raise LLMProviderError(
                f"Réponse vide de {self.provider_name} ({model_id}, finish_reason={finish_reason})",
                provider=self.provider_name,
                retryable=finish_reason != "content_filter",
            )

        usage = response.usage
        reasoning_tokens = 0
        if usage is not None:
            prompt_tokens = int(usage.prompt_tokens or 0)
            completion_tokens = int(usage.completion_tokens or 0)
            details = getattr(usage, "completion_tokens_details", None)
            if details is not None:
                reasoning_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)
            tokens_estimated = False
        else:
            prompt_text = " ".join(m.content for m in messages)
            prompt_tokens = estimate_tokens(prompt_text)
            completion_tokens = estimate_tokens(content)
            tokens_estimated = True

        actual_model = response.model or model_id
        return LLMResult(
            content=content,
            provider=self.provider_name,
            requested_model=model_id,
            actual_model=actual_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            tokens_estimated=tokens_estimated,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
        )

    async def aclose(self) -> None:
        await self._client.close()


class OpenRouterProvider(OpenAICompatibleProvider):
    provider_name = "openrouter"
    default_base_url = "https://openrouter.ai/api/v1"
    max_tokens_param = "max_tokens"

    def __init__(
        self,
        *,
        api_key: str,
        timeout_seconds: float = 30.0,
        app_referer: str = "https://github.com/routefin-ai",
        app_title: str = "routefin-ai",
        hide_app_listing: bool = True,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        headers = {
            "HTTP-Referer": app_referer,
            "X-OpenRouter-Title": app_title,
        }
        if hide_app_listing:
            headers["X-OpenRouter-App-Visibility"] = "hidden"
        super().__init__(
            api_key=api_key,
            base_url=self.default_base_url,
            timeout_seconds=timeout_seconds,
            default_headers=headers,
            http_client=http_client,
        )

    def _build_extra_body(
        self,
        *,
        response_schema: type[BaseModel] | None,
        fallback_models: list[str] | None,
    ) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if fallback_models:
            # OpenRouter accepte `models` en fallback natif (<= 3 entrées).
            # Ne jamais combiner `models` et `fallbacks` (erreur 400).
            extra["models"] = fallback_models[:3]
        if response_schema is not None:
            extra["provider"] = {"require_parameters": True}
        return extra


class OpenAIProvider(OpenAICompatibleProvider):
    provider_name = "openai"
    default_base_url = "https://api.openai.com/v1"
    max_tokens_param = "max_completion_tokens"


class GeminiProvider(OpenAICompatibleProvider):
    provider_name = "gemini"
    default_base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    max_tokens_param = "max_tokens"


class GroqProvider(OpenAICompatibleProvider):
    provider_name = "groq"
    default_base_url = "https://api.groq.com/openai/v1"
    max_tokens_param = "max_tokens"


class ZaiProvider(OpenAICompatibleProvider):
    provider_name = "zai"
    default_base_url = "https://api.z.ai/api/paas/v4/"
    max_tokens_param = "max_tokens"
