import json
from typing import Literal

import httpx
import pytest
from pydantic import BaseModel

from app.core.config import Settings
from app.providers.base import (
    BaseLLMProvider,
    ChatMessage,
    LLMProviderError,
    LLMResult,
)
from app.providers.factory import build_provider
from app.providers.mock import MockProvider
from app.providers.openai_compat import (
    GeminiProvider,
    OpenAIProvider,
    OpenRouterProvider,
)


class TierClassification(BaseModel):
    tier: Literal["simple", "complex"]
    confidence: float
    reason: str


def _completion_payload(
    *,
    model: str,
    content: str | None,
    finish_reason: str = "stop",
    with_usage: bool = True,
    reasoning_tokens: int = 0,
) -> dict:
    payload: dict = {
        "id": "chatcmpl-test-001",
        "object": "chat.completion",
        "created": 1766370000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
    }
    if with_usage:
        payload["usage"] = {
            "prompt_tokens": 42,
            "completion_tokens": 18,
            "total_tokens": 60,
            "completion_tokens_details": {
                "reasoning_tokens": reasoning_tokens,
            },
        }
    return payload


def _make_mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_mock_provider_satisfies_contract_and_schema() -> None:
    provider = MockProvider()
    assert isinstance(provider, BaseLLMProvider)
    res = await provider.generate(
        messages=[ChatMessage(role="user", content="Délai livraison ?")],
        model_id="mock-simple",
        response_schema=TierClassification,
    )
    assert isinstance(res, LLMResult)
    parsed = TierClassification.model_validate_json(res.content)
    assert parsed.tier == "simple"
    assert res.actual_model == "mock-simple"
    assert res.prompt_tokens > 0
    await provider.aclose()


async def test_openrouter_sends_headers_fallbacks_and_tracks_actual_model() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=_completion_payload(
                model="nvidia/nemotron-3.5-super-vl:free",
                content='{"tier":"complex","confidence":0.9,"reason":"Comparatif"}',
                reasoning_tokens=7,
            ),
        )

    client = _make_mock_client(handler)
    provider = OpenRouterProvider(api_key="sk-or-test", http_client=client)
    res = await provider.generate(
        messages=[ChatMessage(role="user", content="Compare 3 laptops")],
        model_id="prime-intellect/intellect-4:free",
        fallback_models=[
            "nvidia/nemotron-3.5-super-vl:free",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "org/fourth-ignored:free",
            "org/fifth-ignored:free",
        ],
        response_schema=TierClassification,
    )
    await provider.aclose()

    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["headers"]["authorization"] == "Bearer sk-or-test"
    assert captured["headers"]["x-openrouter-title"] == "routefin-ai"
    assert captured["body"]["models"] == [
        "nvidia/nemotron-3.5-super-vl:free",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        "org/fourth-ignored:free",
    ]
    assert captured["body"]["provider"] == {"require_parameters": True}
    assert (
        captured["body"]["response_format"]["json_schema"]["schema"]["additionalProperties"]
        is False
    )
    assert res.requested_model == "prime-intellect/intellect-4:free"
    assert res.actual_model == "nvidia/nemotron-3.5-super-vl:free"
    assert res.fallback_used is True
    assert res.reasoning_tokens == 7


@pytest.mark.parametrize(
    ("provider_cls", "expected_url", "expected_max_key"),
    [
        (
            OpenAIProvider,
            "https://api.openai.com/v1/chat/completions",
            "max_completion_tokens",
        ),
        (
            GeminiProvider,
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "max_tokens",
        ),
    ],
)
async def test_openai_and_gemini_adapters_share_contract(
    provider_cls,
    expected_url: str,
    expected_max_key: str,
) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=_completion_payload(model="test-model", content="Bonjour"),
        )

    provider = provider_cls(
        api_key="test-key",
        http_client=_make_mock_client(handler),
    )
    res = await provider.generate(
        messages=[ChatMessage(role="user", content="Test")],
        model_id="test-model",
        max_tokens=256,
    )
    await provider.aclose()

    assert captured["url"] == expected_url
    assert captured["body"][expected_max_key] == 256
    assert res.content == "Bonjour"


async def test_missing_usage_sets_tokens_estimated_flag() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_completion_payload(
                model="liquid/lfm-3-1.7b:free",
                content="Livraison sous 2 à 4 jours ouvrés.",
                with_usage=False,
            ),
        )

    provider = OpenRouterProvider(
        api_key="sk-or-test",
        http_client=_make_mock_client(handler),
    )
    res = await provider.generate(
        messages=[ChatMessage(role="user", content="Délai ?")],
        model_id="liquid/lfm-3-1.7b:free",
    )
    await provider.aclose()

    assert res.tokens_estimated is True
    assert res.prompt_tokens > 0
    assert res.completion_tokens > 0


async def test_empty_content_on_length_raises_provider_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_completion_payload(
                model="liquid/lfm-3-1.7b:free",
                content="",
                finish_reason="length",
            ),
        )

    provider = OpenRouterProvider(
        api_key="sk-or-test",
        http_client=_make_mock_client(handler),
    )
    with pytest.raises(LLMProviderError, match="Réponse vide"):
        await provider.generate(
            messages=[ChatMessage(role="user", content="Question")],
            model_id="liquid/lfm-3-1.7b:free",
        )
    await provider.aclose()


@pytest.mark.parametrize(
    ("status_code", "expected_retryable", "origin"),
    [
        (429, True, "upstream_provider_shared_pool"),
        (401, False, None),
    ],
)
async def test_http_errors_preserve_retryable_and_origin(
    status_code: int,
    expected_retryable: bool,
    origin: str | None,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        headers = {}
        if origin:
            headers["x-openrouter-error-origin"] = origin
        return httpx.Response(
            status_code,
            headers=headers,
            json={"error": {"message": "test error"}},
        )

    provider = OpenRouterProvider(
        api_key="sk-or-test",
        http_client=_make_mock_client(handler),
    )
    with pytest.raises(LLMProviderError) as exc_info:
        await provider.generate(
            messages=[ChatMessage(role="user", content="Ping")],
            model_id="liquid/lfm-3-1.7b:free",
        )
    await provider.aclose()

    assert exc_info.value.status_code == status_code
    assert exc_info.value.retryable is expected_retryable
    assert exc_info.value.error_origin == origin


def test_factory_switches_between_mock_and_live_validation() -> None:
    mock_cfg = Settings(_env_file=None, provider_mode="mock")
    assert isinstance(build_provider("openrouter", mock_cfg), MockProvider)

    live_cfg = Settings(
        _env_file=None,
        provider_mode="live",
        openrouter_api_key="sk-or-v1-real-key-abc",
    )
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_provider("gemini", live_cfg)


async def test_empty_content_on_length_is_not_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_completion_payload(
                model="liquid/lfm-3-1.7b:free",
                content="",
                finish_reason="length",
            ),
        )

    provider = OpenRouterProvider(
        api_key="sk-or-test",
        http_client=_make_mock_client(handler),
    )
    with pytest.raises(LLMProviderError) as exc_info:
        await provider.generate(
            messages=[ChatMessage(role="user", content="Question")],
            model_id="liquid/lfm-3-1.7b:free",
        )
    await provider.aclose()
    assert exc_info.value.retryable is False
    assert exc_info.value.finish_reason == "length"
