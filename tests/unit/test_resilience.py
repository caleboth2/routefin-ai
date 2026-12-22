import json
from pathlib import Path

import httpx
import pytest

from app.api.dependencies import (
    AppContainer,
    build_catalog_system_prompt,
    load_catalog,
)
from app.api.main import create_app
from app.api.orchestrator import RoutePipelineService
from app.cache.entities import load_catalog_brands
from app.cache.semantic_cache import EcommerceSemanticCache
from app.core.config import Settings
from app.finops.ledger import FinOpsLedger
from app.finops.registry import load_model_registry
from app.providers.base import ChatMessage, LLMProviderError, LLMResult
from app.providers.openai_compat import OpenRouterProvider
from app.providers.resilience import (
    AsyncRateLimiter,
    CircuitBreaker,
    ResilientExecutor,
    classify_rate_limit,
)
from app.router.hybrid_router import HybridComplexityRouter


class _NoopCacheBackend:
    async def acheck(self, **kwargs) -> list[dict]:
        return []

    async def astore(self, **kwargs) -> str:
        return "noop"

    async def aclear(self) -> None:
        return None

    async def adrop(self) -> None:
        return None

    async def adisconnect(self) -> None:
        return None


class _HealthyRedis:
    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


@pytest.mark.parametrize(
    ("origin", "limit_source", "message", "remaining", "offset_s", "expected"),
    [
        (
            "client",
            "openrouter_free_tier_per_minute",
            "",
            0,
            20,
            "client_rpm",
        ),
        (
            "client",
            None,
            "Rate limit exceeded: free-models-per-day.",
            0,
            3600,
            "client_daily",
        ),
        (
            "provider",
            "upstream_provider_shared_pool",
            "",
            None,
            None,
            "upstream_pool",
        ),
        (None, None, "", 0, 7200, "client_daily"),
        (None, None, "", 0, 30, "client_rpm"),
    ],
)
def test_classify_rate_limit_distinguishes_all_429_origins(
    origin: str | None,
    limit_source: str | None,
    message: str,
    remaining: int | None,
    offset_s: int | None,
    expected: str,
) -> None:
    now_ep = 1_766_410_000.0
    reset_ms = int((now_ep + offset_s) * 1000) if offset_s is not None else None
    kind = classify_rate_limit(
        status_code=429,
        error_origin=origin,
        limit_source=limit_source,
        message=message,
        rate_limit_remaining=remaining,
        rate_limit_reset_ms=reset_ms,
        now_epoch=now_ep,
    )
    assert kind == expected


async def test_rate_limiter_enforces_min_interval_without_real_sleep() -> None:
    clock = [100.0]
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    limiter = AsyncRateLimiter(
        min_interval_sec=3.5,
        max_concurrency=1,
        clock=lambda: clock[0],
        sleep=fake_sleep,
    )
    async with limiter:
        pass
    clock[0] += 1.0
    async with limiter:
        pass

    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(2.5)


async def test_client_rpm_429_retries_with_retry_after_and_succeeds() -> None:
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    executor = ResilientExecutor(
        rate_limiter=AsyncRateLimiter(min_interval_sec=0.0, sleep=fake_sleep),
        max_attempts=3,
        max_retry_wait_seconds=8.0,
        sleep=fake_sleep,
    )

    async def op() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise LLMProviderError(
                "429 client RPM",
                provider="openrouter",
                status_code=429,
                error_origin="client",
                limit_source="openrouter_free_tier_per_minute",
                rate_limit_kind="client_rpm",
                rate_limit_remaining=0,
                retry_after_seconds=2.0,
                retryable=True,
            )
        return "ok"

    result = await executor.call(
        provider="openrouter",
        model_id="liquid/lfm-3-1.7b:free",
        operation=op,
    )
    assert result == "ok"
    assert attempts == 3
    assert sleeps == [2.0, 2.0]


async def test_upstream_429_skips_same_model_retry_and_trips_circuit() -> None:
    attempts = 0
    clock = [50.0]

    async def fake_sleep(seconds: float) -> None:
        clock[0] += seconds

    executor = ResilientExecutor(
        rate_limiter=AsyncRateLimiter(min_interval_sec=0.0, sleep=fake_sleep),
        circuit_breaker=CircuitBreaker(
            failure_threshold=3,
            cooldown_seconds=60.0,
            clock=lambda: clock[0],
        ),
        sleep=fake_sleep,
    )

    async def op() -> str:
        nonlocal attempts
        attempts += 1
        raise LLMProviderError(
            "429 upstream",
            provider="openrouter",
            status_code=429,
            error_origin="provider",
            limit_source="upstream_provider_shared_pool",
            rate_limit_kind="upstream_pool",
            retryable=True,
        )

    with pytest.raises(LLMProviderError):
        await executor.call(
            provider="openrouter",
            model_id="prime-intellect/intellect-4:free",
            operation=op,
        )

    assert attempts == 1
    assert (
        executor.is_blocked(
            provider="openrouter",
            model_id="prime-intellect/intellect-4:free",
        )
        == "model_circuit_open"
    )
    clock[0] += 61.0
    assert (
        executor.is_blocked(
            provider="openrouter",
            model_id="prime-intellect/intellect-4:free",
        )
        is None
    )


async def test_daily_429_and_400_401_402_never_retry() -> None:
    now_ep = 1_766_410_000.0
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    for status_code, kind in [
        (400, None),
        (401, None),
        (402, None),
        (429, "client_daily"),
    ]:
        attempts = 0
        executor = ResilientExecutor(
            rate_limiter=AsyncRateLimiter(min_interval_sec=0.0, sleep=fake_sleep),
            sleep=fake_sleep,
            now_epoch=lambda: now_ep,
        )

        async def op(code: int = status_code, rl_kind: str | None = kind) -> str:
            nonlocal attempts
            attempts += 1
            reset_ms = int((now_ep + 10_000) * 1000) if rl_kind else None
            raise LLMProviderError(
                f"HTTP {code}",
                provider="openrouter",
                status_code=code,
                error_origin="client" if rl_kind else None,
                rate_limit_kind=rl_kind,
                rate_limit_remaining=0 if rl_kind else None,
                rate_limit_reset_ms=reset_ms,
                retryable=False,
            )

        with pytest.raises(LLMProviderError):
            await executor.call(
                provider="openrouter",
                model_id="liquid/lfm-3-1.7b:free",
                operation=op,
            )
        assert attempts == 1, f"HTTP {status_code} ne doit jamais être retenté"
        if kind == "client_daily":
            assert (
                executor.is_blocked(
                    provider="openrouter",
                    model_id="nvidia/nemotron-3.5-super-vl:free",
                )
                == "daily_quota_open"
            )
    assert sleeps == []


async def test_timeout_504_retries_3_times_then_opens_circuit() -> None:
    attempts = 0
    sleeps: list[float] = []
    clock = [0.0]

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    executor = ResilientExecutor(
        rate_limiter=AsyncRateLimiter(min_interval_sec=0.0, sleep=fake_sleep),
        circuit_breaker=CircuitBreaker(
            failure_threshold=3,
            cooldown_seconds=60.0,
            clock=lambda: clock[0],
        ),
        max_attempts=3,
        max_retry_wait_seconds=8.0,
        sleep=fake_sleep,
    )

    async def op() -> str:
        nonlocal attempts
        attempts += 1
        raise LLMProviderError(
            "504 gateway timeout",
            provider="openrouter",
            status_code=504,
            retryable=True,
        )

    with pytest.raises(LLMProviderError):
        await executor.call(
            provider="openrouter",
            model_id="liquid/lfm-3-1.7b:free",
            operation=op,
        )

    assert attempts == 3
    assert len(sleeps) == 2
    assert (
        executor.is_blocked(
            provider="openrouter",
            model_id="liquid/lfm-3-1.7b:free",
        )
        == "model_circuit_open"
    )


async def test_openrouter_extracts_limit_source_and_reset_headers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={
                "x-openrouter-error-origin": "client",
                "x-ratelimit-remaining": "0",
                "x-ratelimit-reset": "1766448000000",
                "retry-after": "5",
            },
            content=json.dumps(
                {
                    "error": {
                        "message": "Rate limit exceeded: free-models-per-day.",
                        "metadata": {"limit_source": "free_models_per_day"},
                    }
                }
            ),
        )

    provider = OpenRouterProvider(
        api_key="sk-or-test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(LLMProviderError) as exc_info:
        await provider.generate(
            messages=[ChatMessage(role="user", content="Ping")],
            model_id="liquid/lfm-3-1.7b:free",
        )
    await provider.aclose()

    err = exc_info.value
    assert err.status_code == 429
    assert err.error_origin == "client"
    assert err.limit_source == "free_models_per_day"
    assert err.rate_limit_kind == "client_daily"
    assert err.rate_limit_remaining == 0
    assert err.rate_limit_reset_ms == 1766448000000
    assert err.retry_after_seconds == 5.0
    assert err.retryable is False


async def test_pipeline_falls_back_to_second_provider_and_logs_flag(
    tmp_path: Path,
) -> None:
    class Primary504:
        provider_name = "openrouter"

        async def generate(self, **kwargs) -> LLMResult:
            raise LLMProviderError(
                "504 timeout",
                provider="openrouter",
                status_code=504,
                error_origin="provider",
                retryable=True,
            )

        async def aclose(self) -> None:
            return None

    class BackupGroq:
        provider_name = "groq"

        async def generate(self, *, model_id: str, **kwargs) -> LLMResult:
            return LLMResult(
                content="Livraison France : 2 à 4 jours ouvrés.",
                provider="groq",
                requested_model=model_id,
                actual_model=model_id,
                prompt_tokens=90,
                completion_tokens=20,
                latency_ms=140.0,
            )

        async def aclose(self) -> None:
            return None

    registry_yaml = tmp_path / "models.yaml"
    registry_yaml.write_text(
        """registry_version: "test-fallback-v1"
updated_at: "2026-12-22"
strict_free_only: true
baseline_tier: complex
tiers:
  simple:
    primary:
      provider: openrouter
      model_id: "liquid/lfm-3-1.7b:free"
      is_free_tier: true
    fallbacks:
      - provider: groq
        model_id: "qwen/qwen3.8-27b"
        is_free_tier: true
    shadow_pricing:
      reference_model: "google/gemini-3.5-flash-lite"
      input_usd_per_1m: "0.30"
      output_usd_per_1m: "2.50"
      source_url: "https://benchlm.ai/google/api-pricing"
      verified_at: "2026-12-22"
  complex:
    primary:
      provider: openrouter
      model_id: "prime-intellect/intellect-4:free"
      is_free_tier: true
    fallbacks: []
    shadow_pricing:
      reference_model: "anthropic/claude-sonnet-5.6"
      input_usd_per_1m: "2.00"
      output_usd_per_1m: "10.00"
      source_url: "https://platform.claude.com/docs/en/about-claude/pricing"
      verified_at: "2026-12-22"
""",
        encoding="utf-8",
    )

    async def zero_sleep(_: float) -> None:
        return None

    settings = Settings(
        _env_file=None,
        provider_mode="mock",
        models_config_path=registry_yaml,
        ledger_db_path=tmp_path / "ledger.db",
    )
    registry = load_model_registry(registry_yaml)
    catalog = load_catalog(Path("data/catalog_fr.json"))
    ledger = FinOpsLedger(settings.ledger_db_path)
    cache = EcommerceSemanticCache(
        backend=_NoopCacheBackend(),  # type: ignore[arg-type]
        known_brands=load_catalog_brands(Path("data/catalog_fr.json")),
    )
    router = HybridComplexityRouter(
        known_brands=load_catalog_brands(Path("data/catalog_fr.json")),
    )
    executor = ResilientExecutor(
        rate_limiter=AsyncRateLimiter(min_interval_sec=0.0, sleep=zero_sleep),
        max_attempts=3,
        sleep=zero_sleep,
    )
    pipeline = RoutePipelineService(
        registry=registry,
        cache=cache,
        router=router,
        providers={"openrouter": Primary504(), "groq": BackupGroq()},
        ledger=ledger,
        catalog_system_prompt=build_catalog_system_prompt(catalog),
        resilient_executor=executor,
    )
    container = AppContainer(
        settings=settings,
        registry=registry,
        catalog=catalog,
        ledger=ledger,
        cache=cache,
        pipeline=pipeline,
        providers={"openrouter": Primary504(), "groq": BackupGroq()},
        redis_client=_HealthyRedis(),
    )
    app = create_app(injected_container=container)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            res = await client.post(
                "/v1/chat/route",
                json={"query": "Quels sont les délais de livraison en France ?"},
            )
            assert res.status_code == 200
            body = res.json()
            assert body["model_used"] == "qwen/qwen3.8-27b"
            assert body["fallback_triggered"] is True

            metrics = (await client.get("/v1/metrics/finops")).json()
            assert metrics["fallback_count"] == 1
