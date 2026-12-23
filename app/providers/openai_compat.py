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
from app.providers.resilience import (
    classify_rate_limit,
    parse_int_header,
    parse_retry_after_seconds,
)

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


def _extract_error_details(
    response: httpx.Response | None,
    *,
    status_code: int,
    fallback_message: str,
) -> dict[str, Any]:
    """Extrait headers de quota et métadonnées JSON OpenRouter/OpenAI."""
    if response is None:
        return {
            "error_origin": None,
            "limit_source": None,
            "rate_limit_remaining": None,
            "rate_limit_reset_ms": None,
            "retry_after_seconds": None,
            "rate_limit_kind": "unknown" if status_code == 429 else None,
            "message": fallback_message,
        }

    headers = response.headers
    origin = headers.get("x-openrouter-error-origin")
    remaining = parse_int_header(headers.get("x-ratelimit-remaining"))
    reset_ms = parse_int_header(headers.get("x-ratelimit-reset"))
    retry_after = parse_retry_after_seconds(headers.get("retry-after"))

    limit_source: str | None = None
    body_message = fallback_message
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            raw_msg = err.get("message")
            if isinstance(raw_msg, str) and raw_msg.strip():
                body_message = raw_msg.strip()
            meta = err.get("metadata")
            if isinstance(meta, dict):
                raw_source = meta.get("limit_source")
                if isinstance(raw_source, str) and raw_source.strip():
                    limit_source = raw_source.strip()
                if retry_after is None:
                    retry_after = parse_retry_after_seconds(meta.get("retry_after_seconds"))

    kind = classify_rate_limit(
        status_code=status_code,
        error_origin=origin,
        limit_source=limit_source,
        message=body_message,
        rate_limit_remaining=remaining,
        rate_limit_reset_ms=reset_ms,
    )
    return {
        "error_origin": origin,
        "limit_source": limit_source,
        "rate_limit_remaining": remaining,
        "rate_limit_reset_ms": reset_ms,
        "retry_after_seconds": retry_after,
        "rate_limit_kind": kind,
        "message": body_message,
    }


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
            details = _extract_error_details(
                exc.response,
                status_code=exc.status_code,
                fallback_message=str(exc),
            )
            status = exc.status_code
            rate_limit_kind = details["rate_limit_kind"]
            retryable = status in RETRYABLE_STATUS_CODES and (rate_limit_kind != "client_daily")
            raise LLMProviderError(
                f"Erreur HTTP {status} sur {self.provider_name} ({model_id})",
                provider=self.provider_name,
                status_code=status,
                error_origin=details["error_origin"],
                retryable=retryable,
                limit_source=details["limit_source"],
                rate_limit_kind=rate_limit_kind,
                rate_limit_remaining=details["rate_limit_remaining"],
                rate_limit_reset_ms=details["rate_limit_reset_ms"],
                retry_after_seconds=details["retry_after_seconds"],
            ) from exc

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        choice = response.choices[0] if response.choices else None
        content = (choice.message.content or "").strip() if choice else ""
        finish_reason = choice.finish_reason if choice else None

        if not content:
            raise LLMProviderError(
                f"Réponse vide de {self.provider_name} ({model_id}, finish_reason={finish_reason})",
                provider=self.provider_name,
                retryable=finish_reason not in ("content_filter", "length"),
                finish_reason=finish_reason,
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
