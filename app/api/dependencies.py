import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import redis.asyncio as aioredis

from app.api.orchestrator import RoutePipelineService
from app.cache.entities import load_catalog_brands
from app.cache.semantic_cache import EcommerceSemanticCache
from app.core.config import Settings
from app.finops.ledger import FinOpsLedger
from app.finops.registry import ModelRegistry, load_model_registry
from app.providers.base import BaseLLMProvider
from app.providers.factory import build_provider
from app.providers.resilience import AsyncRateLimiter, ResilientExecutor
from app.router.hybrid_router import HybridComplexityRouter
from app.schemas.commerce import EcommerceCatalog


def load_catalog(path: Path | str) -> EcommerceCatalog:
    raw = Path(path).read_text(encoding="utf-8")
    return EcommerceCatalog.model_validate_json(raw)


def build_catalog_system_prompt(catalog: EcommerceCatalog) -> str:
    product_lines = [
        f"- {p.sku} | {p.name} | {p.price_eur:.2f} EUR | "
        f"stock={p.stock_qty} | garantie={p.warranty_months} mois"
        for p in catalog.products
    ]
    zone_lines = [
        f"- {z.zone}: standard {z.standard_days} ({z.standard_fee_eur:.2f} EUR, "
        f"gratuite dès {z.free_shipping_threshold_eur or 'N/A'} EUR), "
        f"express {z.express_days or 'N/A'} ({z.express_fee_eur or 'N/A'} EUR)"
        for z in catalog.policies.shipping_zones
    ]
    payments = ", ".join(catalog.policies.payment_methods)
    return (
        "Tu es l'assistant support e-commerce francophone de la boutique. "
        "Réponds de façon concise, factuelle et uniquement à partir des "
        "données ci-dessous. Si une information manque (ex. suivi précis "
        "d'un colis), indique-le clairement sans inventer.\n\n"
        f"Catalogue ({catalog.catalog_version}) :\n"
        + "\n".join(product_lines)
        + "\n\nLivraison :\n"
        + "\n".join(zone_lines)
        + f"\n\nRetours ({catalog.policies.returns.window_days} jours) : "
        + catalog.policies.returns.partial_refund_rules
        + f"\n\nPaiements : {payments}"
        + f"\nSupport : {catalog.policies.support_hours}"
    )


@dataclass
class AppContainer:
    settings: Settings
    registry: ModelRegistry
    catalog: EcommerceCatalog
    ledger: FinOpsLedger
    cache: EcommerceSemanticCache
    pipeline: RoutePipelineService
    providers: dict[str, BaseLLMProvider]
    redis_client: Any
    cache_name: str = "routefin_semantic_cache"


async def build_container(settings: Settings) -> AppContainer:
    registry = load_model_registry(settings.models_config_path)
    catalog = load_catalog(settings.catalog_path)
    system_prompt = build_catalog_system_prompt(catalog)
    ledger = FinOpsLedger(settings.ledger_db_path)

    redis_client = aioredis.from_url(
        settings.redis_url,
        socket_connect_timeout=2.0,
        decode_responses=True,
    )
    await redis_client.ping()

    cache_name = "routefin_semantic_cache"
    cache = await asyncio.to_thread(
        EcommerceSemanticCache.from_redis,
        redis_url=settings.redis_url,
        cache_name=cache_name,
        distance_threshold=settings.cache_distance_threshold,
        default_ttl_seconds=settings.cache_ttl_seconds,
        fastembed_cache_path=settings.fastembed_cache_path,
        catalog_path=settings.catalog_path,
    )

    # Un seul client HTTP partagé par fournisseur déclaré dans models.yaml.
    provider_names: set[str] = set()
    for tier_name in ("simple", "complex"):
        for spec in registry.iter_chain(tier_name):  # type: ignore[arg-type]
            provider_names.add(spec.provider)

    providers: dict[str, BaseLLMProvider] = {}
    for name in sorted(provider_names):
        try:
            providers[name] = build_provider(name, settings)  # type: ignore[arg-type]
        except ValueError:
            # Autorise un provider fallback optionnel sans clé configurée.
            continue

    if not providers:
        await cache.aclose()
        await redis_client.aclose()
        raise RuntimeError("Aucun provider LLM initialisable avec ce .env.")

    simple_tier = registry.get_tier("simple")
    classifier_provider = providers.get(simple_tier.primary.provider)
    router = HybridComplexityRouter(
        classifier_provider=classifier_provider,
        classifier_model_id=simple_tier.primary.model_id,
        classifier_fallbacks=simple_tier.openrouter_models_chain(limit=3)[1:]
        if simple_tier.primary.provider == "openrouter"
        else None,
        classifier_timeout_seconds=settings.router_classifier_timeout_seconds,
        known_brands=load_catalog_brands(settings.catalog_path),
    )

    resilient_executor = ResilientExecutor(
        rate_limiter=AsyncRateLimiter(
            min_interval_sec=settings.rate_limit_min_interval_sec,
            max_concurrency=1,
        ),
        max_attempts=3,
    )

    pipeline = RoutePipelineService(
        registry=registry,
        cache=cache,
        router=router,
        providers=providers,
        ledger=ledger,
        catalog_system_prompt=system_prompt,
        resilient_executor=resilient_executor,
    )

    return AppContainer(
        settings=settings,
        registry=registry,
        catalog=catalog,
        ledger=ledger,
        cache=cache,
        pipeline=pipeline,
        providers=providers,
        redis_client=redis_client,
        cache_name=cache_name,
    )


async def aclose_container(container: AppContainer) -> None:
    await container.cache.aclose()
    for provider in container.providers.values():
        await provider.aclose()
    if hasattr(container.redis_client, "aclose"):
        await container.redis_client.aclose()
