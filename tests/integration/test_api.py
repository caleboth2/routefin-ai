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
from app.providers.base import LLMProviderError, LLMResult
from app.providers.mock import MockProvider
from app.router.hybrid_router import HybridComplexityRouter


class InMemorySemanticBackend:
    """Backend mémoire fidèle pour tester cache hit/miss et entity guard."""

    def __init__(self) -> None:
        self.entries: list[dict] = []

    async def acheck(
        self,
        *,
        prompt: str,
        num_results: int = 1,
        filter_expression=None,
        distance_threshold: float = 0.10,
        return_fields=None,
    ) -> list[dict]:
        # Simule une proximité vectorielle forte sur les questions partageant
        # le thème "livraison" ou identiques, afin de prouver l'entity guard.
        hits: list[dict] = []
        norm = prompt.lower()
        for entry in self.entries:
            e_norm = entry["prompt"].lower()
            if e_norm == norm:
                dist = 0.01
            elif "livraison" in norm and "livraison" in e_norm:
                dist = 0.05
            else:
                continue
            if dist <= distance_threshold:
                hits.append({**entry, "vector_distance": dist})
        hits.sort(key=lambda item: item["vector_distance"])
        return hits[:num_results]

    async def astore(
        self,
        *,
        prompt: str,
        response: str,
        metadata: dict | None = None,
        filters: dict | None = None,
        ttl: int | None = None,
    ) -> str:
        self.entries.append(
            {
                "prompt": prompt,
                "response": response,
                "metadata": metadata or {},
                "filters": filters or {},
                "ttl": ttl,
            }
        )
        return f"mem:{len(self.entries)}"

    async def aclear(self) -> None:
        self.entries.clear()

    async def adrop(self) -> None:
        self.entries.clear()

    async def adisconnect(self) -> None:
        return None


class FakeRedisClient:
    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy

    async def ping(self) -> bool:
        if not self.healthy:
            raise ConnectionError("Redis unreachable")
        return True

    async def aclose(self) -> None:
        return None


class ErrorProvider:
    provider_name = "openrouter"

    def __init__(self, status_code: int = 429) -> None:
        self._status_code = status_code

    async def generate(self, **kwargs) -> LLMResult:
        raise LLMProviderError(
            f"Simulated HTTP {self._status_code}",
            provider="openrouter",
            status_code=self._status_code,
            error_origin="upstream_provider_shared_pool",
            retryable=self._status_code == 429,
        )

    async def aclose(self) -> None:
        return None


def _build_test_app(
    tmp_path: Path,
    *,
    app_env: str = "dev",
    admin_api_key: str | None = None,
    provider=None,
    redis_healthy: bool = True,
):
    settings = Settings(
        _env_file=None,
        app_env=app_env,  # type: ignore[arg-type]
        provider_mode="mock",
        admin_api_key=admin_api_key,
        ledger_db_path=tmp_path / "ledger.db",
    )
    registry = load_model_registry(Path("config/models.yaml"))
    catalog = load_catalog(Path("data/catalog_fr.json"))
    ledger = FinOpsLedger(settings.ledger_db_path)
    backend = InMemorySemanticBackend()
    cache = EcommerceSemanticCache(
        backend=backend,  # type: ignore[arg-type]
        distance_threshold=settings.cache_distance_threshold,
        known_brands=load_catalog_brands(Path("data/catalog_fr.json")),
    )
    llm_provider = provider or MockProvider(provider_name="openrouter")
    router = HybridComplexityRouter(
        classifier_provider=llm_provider,
        classifier_model_id=registry.get_tier("simple").primary.model_id,
        known_brands=load_catalog_brands(Path("data/catalog_fr.json")),
    )
    pipeline = RoutePipelineService(
        registry=registry,
        cache=cache,
        router=router,
        providers={"openrouter": llm_provider},
        ledger=ledger,
        catalog_system_prompt=build_catalog_system_prompt(catalog),
    )
    container = AppContainer(
        settings=settings,
        registry=registry,
        catalog=catalog,
        ledger=ledger,
        cache=cache,
        pipeline=pipeline,
        providers={"openrouter": llm_provider},
        redis_client=FakeRedisClient(healthy=redis_healthy),
    )
    return create_app(injected_container=container), backend


async def test_health_ok_and_degraded(tmp_path: Path) -> None:
    app_ok, _ = _build_test_app(tmp_path, redis_healthy=True)
    async with app_ok.router.lifespan_context(app_ok):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_ok),
            base_url="http://test",
        ) as client:
            res = await client.get("/health")
    assert res.status_code == 200
    assert res.json()["redis"] == "connected"
    assert res.json()["catalog_products"] == 16

    app_bad, _ = _build_test_app(tmp_path / "bad", redis_healthy=False)
    async with app_bad.router.lifespan_context(app_bad):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_bad),
            base_url="http://test",
        ) as client:
            res = await client.get("/health")
    assert res.status_code == 503
    assert res.json()["status"] == "degraded"


async def test_full_pipeline_cache_hit_entity_miss_and_metrics(
    tmp_path: Path,
) -> None:
    app, backend = _build_test_app(tmp_path)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            # 1. Premier appel FAQ France -> MISS puis stockage cache
            r1 = await client.post(
                "/v1/chat/route",
                json={"query": "Quels sont les délais de livraison en France ?"},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["route_taken"] == "simple"
            assert d1["saved_usd"] > 0

            # 2. Reformulation France -> CACHE HIT
            r2 = await client.post(
                "/v1/chat/route",
                json={"query": "Combien de temps pour la livraison en France ?"},
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["route_taken"] == "cache"
            assert d2["model_used"] == "redis:8"
            assert d2["shadow_cost_usd"] == 0.0
            assert d2["saved_usd"] > 0

            # 3. Piège géographique Douala -> MISS malgré distance 0.05
            r3 = await client.post(
                "/v1/chat/route",
                json={"query": "Quels sont les délais de livraison à Douala ?"},
            )
            assert r3.status_code == 200
            assert r3.json()["route_taken"] == "simple"

            # 4. Commande personnelle -> bypass lecture et écriture cache
            entries_before = len(backend.entries)
            r4 = await client.post(
                "/v1/chat/route",
                json={"query": "Où est ma commande CMD-12345 ?"},
            )
            assert r4.status_code == 200
            assert r4.json()["route_taken"] == "simple"
            assert len(backend.entries) == entries_before

            # 5. Requête complexe -> tier complex
            r5 = await client.post(
                "/v1/chat/route",
                json={
                    "query": (
                        "Compare l'iPhone 15 128 Go et le Galaxy S24 256 Go "
                        "pour un budget de 800 EUR max."
                    )
                },
            )
            assert r5.status_code == 200
            assert r5.json()["route_taken"] == "complex"

            # 6. Agrégats FinOps cohérents
            metrics = await client.get("/v1/metrics/finops")
            assert metrics.status_code == 200
            m = metrics.json()
            assert m["total_requests"] == 5
            assert m["cache_hits"] == 1
            assert m["simple_requests"] == 3
            assert m["complex_requests"] == 1
            assert m["cache_hit_rate"] == 20.0
            assert m["saved_pct"] > 0


async def test_catalog_context_and_force_tier_bypass_cache(
    tmp_path: Path,
) -> None:
    app, backend = _build_test_app(tmp_path)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            r1 = await client.post(
                "/v1/chat/route",
                json={
                    "query": "Quel est le prix du PHN-101 ?",
                    "catalog_context": "Promo exceptionnelle : 499 EUR.",
                },
            )
            assert r1.status_code == 200
            assert len(backend.entries) == 0

            r2 = await client.post(
                "/v1/chat/route",
                json={
                    "query": "Quel est le prix du PHN-101 ?",
                    "force_tier": "complex",
                },
            )
            assert r2.status_code == 200
            assert r2.json()["route_taken"] == "complex"
            assert len(backend.entries) == 0


async def test_budget_guard_downgrades_or_rejects(tmp_path: Path) -> None:
    app, _ = _build_test_app(tmp_path)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            # Budget serré : trop bas pour complex, suffisant pour simple
            r_clamp = await client.post(
                "/v1/chat/route",
                json={
                    "query": "Compare l'iPhone 15 et le Galaxy S24.",
                    "max_budget_usd": 0.005,
                },
            )
            assert r_clamp.status_code == 200
            assert r_clamp.json()["route_taken"] == "simple"
            assert r_clamp.json()["classifier_source"] == "guardrail"

            # Budget micro-centime impossible -> HTTP 422
            r_fail = await client.post(
                "/v1/chat/route",
                json={
                    "query": "Quel est le prix du PHN-101 ?",
                    "max_budget_usd": 0.00001,
                },
            )
            assert r_fail.status_code == 422


async def test_provider_429_maps_to_http_429_and_records_error_event(
    tmp_path: Path,
) -> None:
    app, _ = _build_test_app(tmp_path, provider=ErrorProvider(status_code=429))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            res = await client.post(
                "/v1/chat/route",
                json={"query": "Quels sont les délais de livraison en France ?"},
            )
            assert res.status_code == 429

            metrics = (await client.get("/v1/metrics/finops")).json()
            assert metrics["total_requests"] == 1
            assert metrics["successful_requests"] == 0
            assert metrics["error_requests"] == 1


@pytest.mark.parametrize(
    ("app_env", "configured_key", "header_value", "expected_status"),
    [
        ("dev", "secret-123", None, 403),
        ("dev", "secret-123", "wrong", 403),
        ("dev", "secret-123", "secret-123", 200),
        ("prod", None, None, 403),
    ],
)
async def test_delete_cache_admin_protection(
    tmp_path: Path,
    app_env: str,
    configured_key: str | None,
    header_value: str | None,
    expected_status: int,
) -> None:
    app, backend = _build_test_app(
        tmp_path,
        app_env=app_env,
        admin_api_key=configured_key,
    )
    backend.entries.append({"prompt": "a", "response": "b"})
    headers = {"X-Admin-Key": header_value} if header_value else {}
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            res = await client.delete("/v1/cache", headers=headers)
    assert res.status_code == expected_status
    if expected_status == 200:
        assert backend.entries == []
    else:
        assert len(backend.entries) == 1
