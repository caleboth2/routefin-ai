from pathlib import Path
from typing import Any

import pytest

from app.api.orchestrator import RoutePipelineService
from app.cache.semantic_cache import EcommerceSemanticCache
from app.finops.registry import load_model_registry
from app.providers.base import ChatMessage, LLMProviderError, LLMResult


class _LengthThenOkProvider:
    provider_name = "openrouter"

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str] | None]] = []

    async def generate(
        self,
        *,
        messages: list[ChatMessage],
        model_id: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_schema: Any = None,
        fallback_models: list[str] | None = None,
    ) -> LLMResult:
        self.calls.append((model_id, fallback_models))
        if len(self.calls) == 1:
            raise LLMProviderError(
                f"Reponse vide ({model_id}, finish_reason=length)",
                provider="openrouter",
                retryable=False,
                finish_reason="length",
            )
        return LLMResult(
            content="Retour possible sous 30 jours.",
            provider="openrouter",
            requested_model=model_id,
            actual_model=model_id,
            prompt_tokens=20,
            completion_tokens=10,
            latency_ms=42.0,
            finish_reason="stop",
        )

    async def aclose(self) -> None:
        return None


class _FakeFloatNoiseBackend:
    def __init__(self, distance: float) -> None:
        self._distance = distance

    async def acheck(self, **_: Any) -> list[dict[str, Any]]:
        return [
            {
                "prompt": "Delai de livraison en France ?",
                "response": "2 a 4 jours ouvres.",
                "metadata": {
                    "tokens_in": 100,
                    "tokens_out": 20,
                    "original_model": "liquid/lfm-3-1.7b:free",
                },
                "vector_distance": self._distance,
            }
        ]


async def test_execute_with_fallback_unblocks_openrouter_on_length() -> None:
    registry = load_model_registry(Path("config/models.yaml"))
    provider = _LengthThenOkProvider()
    service = RoutePipelineService.__new__(RoutePipelineService)
    service._registry = registry
    service._providers = {"openrouter": provider}
    service._resilient_executor = None

    result, spec, fallback_triggered = await service._execute_with_fallback(
        tier_name="simple",
        messages=[ChatMessage(role="user", content="Politique de retour ?")],
        request_id="req-fallback-length",
    )

    assert len(provider.calls) == 2
    assert provider.calls[0][0] == "liquid/lfm-3-1.7b:free"
    assert provider.calls[1][0] == "nvidia/nemotron-3.5-lightning:free"
    assert spec.model_id == "nvidia/nemotron-3.5-lightning:free"
    assert result.actual_model == "nvidia/nemotron-3.5-lightning:free"
    assert fallback_triggered is True


@pytest.mark.parametrize(
    ("raw_distance", "expected_distance"),
    [
        (-5.96046447754e-08, 0.0),
        (2.0000001, 2.0),
    ],
)
async def test_semantic_cache_clamps_float32_distance_noise(
    raw_distance: float,
    expected_distance: float,
) -> None:
    cache = EcommerceSemanticCache(backend=_FakeFloatNoiseBackend(raw_distance))  # type: ignore[arg-type]
    result = await cache.lookup(
        prompt="Delai de livraison en France ?",
        tenant_id="shop_fr_demo",
    )

    assert result.hit is True
    assert result.distance == expected_distance
