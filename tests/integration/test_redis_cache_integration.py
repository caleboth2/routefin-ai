import os
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import redis.asyncio as aioredis
from redisvl.extensions.cache.llm import SemanticCache
from redisvl.utils.vectorize import CustomVectorizer

from app.api.dependencies import (
    AppContainer,
    build_catalog_system_prompt,
    load_catalog,
)
from app.api.main import create_app
from app.api.orchestrator import RoutePipelineService
from app.cache.entities import load_catalog_brands, normalize_text
from app.cache.semantic_cache import EcommerceSemanticCache
from app.core.config import Settings
from app.finops.ledger import FinOpsLedger
from app.finops.registry import load_model_registry
from app.providers.mock import MockProvider
from app.router.hybrid_router import HybridComplexityRouter

pytestmark = pytest.mark.integration

REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
REQUIRE_REDIS = os.getenv("REQUIRE_REDIS", "0") == "1"


def _deterministic_vec(text: str) -> list[float]:
    """Vecteurs 4D déterministes pour tester Redis 8 sans télécharger ONNX.

    Simule volontairement une proximité cosinus élevée entre :
    - deux vraies reformulations France (doit HIT),
    - un piège géographique France/Douala (distance ~0.01, bloqué par garde),
    - deux numéros de commande différents (distance ~0.00, bypassé),
    tout en éloignant les requêtes d'autres thèmes.
    """
    norm = normalize_text(text)
    if "livraison" in norm and "douala" in norm:
        return [0.99, 0.14, 0.0, 0.0]
    if "livraison" in norm and "france" in norm:
        return [1.0, 0.0, 0.0, 0.0]
    if "commande" in norm or "cmd-" in norm:
        return [0.0, 0.0, 1.0, 0.0]
    return [0.0, 0.0, 0.0, 1.0]


def _make_test_vectorizer() -> CustomVectorizer:
    async def _aembed_one(text: str, **_) -> list[float]:
        return _deterministic_vec(text)

    async def _aembed_many(texts: list[str], **_) -> list[list[float]]:
        return [_deterministic_vec(t) for t in texts]

    return CustomVectorizer(
        embed=lambda text, **_: _deterministic_vec(text),
        embed_many=lambda texts, **_: [_deterministic_vec(t) for t in texts],
        aembed=_aembed_one,
        aembed_many=_aembed_many,
        dtype="float32",
    )


async def _ensure_redis_or_skip() -> aioredis.Redis:
    client = aioredis.from_url(
        REDIS_URL,
        socket_connect_timeout=1.5,
        decode_responses=True,
    )
    try:
        await client.ping()
    except Exception as exc:
        await client.aclose()
        if REQUIRE_REDIS:
            pytest.fail(f"REQUIRE_REDIS=1 mais Redis 8 est injoignable ({REDIS_URL}) : {exc}")
        pytest.skip(f"Redis 8 non disponible localement ({REDIS_URL}).")
    return client


async def test_api_end_to_end_with_real_redis8(tmp_path: Path) -> None:
    redis_client = await _ensure_redis_or_skip()
    cache_name = f"routefin_ci_{uuid4().hex[:10]}"
    backend = SemanticCache(
        name=cache_name,
        redis_url=REDIS_URL,
        vectorizer=_make_test_vectorizer(),
        distance_threshold=0.10,
        ttl=3600,
        filterable_fields=[
            {"name": "tenant_id", "type": "tag"},
            {"name": "category", "type": "tag"},
        ],
        overwrite=True,
        refresh_ttl_on_hit=False,
    )
    catalog_path = Path("data/catalog_fr.json")
    registry = load_model_registry(Path("config/models.yaml"))
    catalog = load_catalog(catalog_path)
    brands = load_catalog_brands(catalog_path)
    settings = Settings(
        _env_file=None,
        app_env="test",
        provider_mode="mock",
        redis_url=REDIS_URL,
        ledger_db_path=tmp_path / "ci_ledger.db",
    )
    cache = EcommerceSemanticCache(
        backend=backend,
        distance_threshold=0.10,
        known_brands=brands,
    )
    provider = MockProvider(provider_name="openrouter")
    router = HybridComplexityRouter(
        classifier_provider=provider,
        classifier_model_id=registry.get_tier("simple").primary.model_id,
        known_brands=brands,
    )
    ledger = FinOpsLedger(settings.ledger_db_path)
    pipeline = RoutePipelineService(
        registry=registry,
        cache=cache,
        router=router,
        providers={"openrouter": provider},
        ledger=ledger,
        catalog_system_prompt=build_catalog_system_prompt(catalog),
        catalog_version=catalog.catalog_version,
    )
    container = AppContainer(
        settings=settings,
        registry=registry,
        catalog=catalog,
        ledger=ledger,
        cache=cache,
        pipeline=pipeline,
        providers={"openrouter": provider},
        redis_client=redis_client,
        cache_name=cache_name,
    )
    app = create_app(injected_container=container)

    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://ci-test",
            ) as client:
                # 1. Health check connecté au vrai Redis 8
                health = await client.get("/health")
                assert health.status_code == 200
                assert health.json()["redis"] == "connected"

                # 2. Seed FAQ France -> MISS + écriture Redis 8
                r1 = await client.post(
                    "/v1/chat/route",
                    json={
                        "query": "Quels sont les délais de livraison en France ?",
                        "tenant_id": "ci_shop_a",
                    },
                    headers={"X-Request-ID": "ci-req-001"},
                )
                assert r1.status_code == 200
                assert r1.headers["x-request-id"] == "ci-req-001"
                assert r1.json()["route_taken"] == "simple"

                # 3. Reformulation France (même tenant) -> HIT réel Redis 8
                r2 = await client.post(
                    "/v1/chat/route",
                    json={
                        "query": "Combien de temps prend la livraison en France ?",
                        "tenant_id": "ci_shop_a",
                    },
                )
                assert r2.status_code == 200
                assert r2.json()["route_taken"] == "cache"
                assert r2.json()["model_used"] == "redis:8"
                assert r2.json()["shadow_cost_usd"] == 0.0

                # 4. Isolation multi-tenant : autre tenant -> MISS forcé
                r_tenant = await client.post(
                    "/v1/chat/route",
                    json={
                        "query": "Combien de temps prend la livraison en France ?",
                        "tenant_id": "ci_shop_b",
                    },
                )
                assert r_tenant.status_code == 200
                assert r_tenant.json()["route_taken"] == "simple"

                # 5. Piège géographique (cosinus ~0.01 mais Douala != France)
                r_trap = await client.post(
                    "/v1/chat/route",
                    json={
                        "query": "Quels sont les délais de livraison à Douala ?",
                        "tenant_id": "ci_shop_a",
                    },
                )
                assert r_trap.status_code == 200
                assert r_trap.json()["route_taken"] == "simple"

                # 6. Suivi commande personnel -> bypass cache
                r_cmd1 = await client.post(
                    "/v1/chat/route",
                    json={
                        "query": "Où est ma commande CMD-12345 ?",
                        "tenant_id": "ci_shop_a",
                    },
                )
                r_cmd2 = await client.post(
                    "/v1/chat/route",
                    json={
                        "query": "Où est ma commande CMD-99999 ?",
                        "tenant_id": "ci_shop_a",
                    },
                )
                assert r_cmd1.json()["route_taken"] == "simple"
                assert r_cmd2.json()["route_taken"] == "simple"

                # 7. Métriques FinOps cohérentes (6 requêtes ci_shop_a + ci_shop_b)
                metrics = await client.get("/v1/metrics/finops")
                assert metrics.status_code == 200
                body = metrics.json()
                assert body["total_requests"] == 6
                assert body["cache_hits"] == 1
                assert body["simple_requests"] == 5

                # 8. Nettoyage via DELETE /v1/cache
                clr = await client.delete("/v1/cache")
                assert clr.status_code == 200
                assert clr.json()["status"] == "cleared"
    finally:
        await cache.drop()
        await cache.aclose()
        await redis_client.aclose()
