import logging
from decimal import Decimal

from app.cache.entities import normalize_text
from app.cache.semantic_cache import EcommerceSemanticCache
from app.finops.calculator import (
    calculate_request_costs,
    compute_token_cost,
    quantize_cost,
    round_display_usd,
)
from app.finops.ledger import EventStatus, FinOpsLedger, LedgerEvent
from app.finops.registry import ModelRegistry, ModelSpec, TierName
from app.providers.base import (
    BaseLLMProvider,
    ChatMessage,
    LLMProviderError,
    LLMResult,
    estimate_tokens,
)
from app.router.hybrid_router import HybridComplexityRouter, infer_cache_category
from app.schemas.commerce import ClassifierSource, QueryRequest, QueryResponse

logger = logging.getLogger(__name__)


class BudgetExceededError(ValueError):
    """Levée si max_budget_usd est inférieur au coût plafond du tier simple."""


def _map_error_status(exc: LLMProviderError) -> EventStatus:
    if exc.status_code == 429:
        return "rate_limited"
    if exc.status_code in (408, 504):
        return "timeout"
    return "error"


class RoutePipelineService:
    """Orchestre cache sémantique, routeur hybride, LLM/fallback et Ledger."""

    def __init__(
        self,
        *,
        registry: ModelRegistry,
        cache: EcommerceSemanticCache,
        router: HybridComplexityRouter,
        providers: dict[str, BaseLLMProvider],
        ledger: FinOpsLedger,
        catalog_system_prompt: str,
    ) -> None:
        self._registry = registry
        self._cache = cache
        self._router = router
        self._providers = providers
        self._ledger = ledger
        self._catalog_system_prompt = catalog_system_prompt

    def _estimate_worst_case_usd(
        self,
        *,
        tier_name: TierName,
        system_prompt: str,
        user_query: str,
    ) -> Decimal:
        tier_cfg = self._registry.get_tier(tier_name)
        est_in = estimate_tokens(f"{system_prompt} {user_query}")
        return compute_token_cost(
            tokens_in=est_in,
            tokens_out=tier_cfg.max_tokens_default,
            pricing=tier_cfg.shadow_pricing,
        )

    def _build_system_prompt(self, catalog_context: str | None) -> str:
        if not catalog_context:
            return self._catalog_system_prompt
        return (
            f"{self._catalog_system_prompt}\n\n"
            f"Contexte spécifique fourni par la requête :\n{catalog_context}"
        )

    async def _execute_with_fallback(
        self,
        *,
        tier_name: TierName,
        messages: list[ChatMessage],
    ) -> tuple[LLMResult, ModelSpec, bool]:
        tier_cfg = self._registry.get_tier(tier_name)
        chain = self._registry.iter_chain(tier_name)
        openrouter_chain_sent = False
        dead_providers: set[str] = set()
        last_error: LLMProviderError | None = None

        for idx, spec in enumerate(chain):
            if spec.provider in dead_providers:
                continue
            if spec.provider == "openrouter" and openrouter_chain_sent:
                # Les fallbacks OpenRouter ont déjà été envoyés via `models`.
                continue

            provider = self._providers.get(spec.provider)
            if provider is None:
                continue

            fallback_models: list[str] | None = None
            if spec.provider == "openrouter":
                fallback_models = [
                    fb.model_id for fb in chain[idx + 1 :] if fb.provider == "openrouter"
                ][:3]
                openrouter_chain_sent = True

            try:
                result = await provider.generate(
                    messages=messages,
                    model_id=spec.model_id,
                    temperature=0.0,
                    max_tokens=tier_cfg.max_tokens_default,
                    fallback_models=fallback_models or None,
                )
            except LLMProviderError as exc:
                last_error = exc
                if exc.status_code in (400, 401, 403):
                    dead_providers.add(spec.provider)
                continue

            cross_tier_fallback = idx > 0 or result.fallback_used
            return result, spec, cross_tier_fallback

        if last_error is not None:
            raise last_error
        raise LLMProviderError(
            f"Aucun provider disponible pour le tier '{tier_name}'.",
            provider="none",
            status_code=503,
            retryable=False,
        )

    async def handle_query(
        self,
        request: QueryRequest,
        *,
        request_id: str,
    ) -> QueryResponse:
        incoming_fp = self._cache.fingerprint(request.query)
        bypass_reason: str | None = None
        if incoming_fp.is_personal_order:
            bypass_reason = "personal_order"
        elif request.catalog_context is not None:
            # Empêche d'empoisonner le cache partagé avec un contexte custom.
            bypass_reason = "custom_catalog_context"
        elif request.force_tier is not None:
            bypass_reason = "forced_tier"

        cache_lookup_ms = 0.0
        cache_distance: float | None = None

        # 1. Recherche dans le cache sémantique (hors bypass).
        if bypass_reason is None:
            cache_res = await self._cache.lookup(
                prompt=request.query,
                tenant_id=request.tenant_id,
                category=None,
            )
            cache_lookup_ms = cache_res.lookup_latency_ms
            cache_distance = cache_res.distance

            if cache_res.hit and cache_res.response is not None:
                has_meta_tokens = (
                    cache_res.avoided_tokens_in > 0 or cache_res.avoided_tokens_out > 0
                )
                cost = calculate_request_costs(
                    route_taken="cache",
                    registry=self._registry,
                    avoided_tokens_in=(cache_res.avoided_tokens_in if has_meta_tokens else None),
                    avoided_tokens_out=(cache_res.avoided_tokens_out if has_meta_tokens else None),
                    prompt_text=request.query,
                    response_text=cache_res.response,
                )
                self._ledger.record(
                    LedgerEvent(
                        request_id=request_id,
                        tenant_id=request.tenant_id,
                        route_taken="cache",
                        classifier_source="semantic_cache",
                        requested_model=cache_res.original_model,
                        actual_model="redis:8",
                        fallback_triggered=False,
                        tokens_in=0,
                        tokens_out=0,
                        reasoning_tokens=0,
                        tokens_estimated=cost.tokens_estimated,
                        real_cost_usd=cost.real_cost_usd,
                        shadow_cost_usd=cost.shadow_cost_usd,
                        baseline_shadow_cost_usd=cost.baseline_shadow_cost_usd,
                        saved_usd=cost.saved_usd,
                        router_overhead_ms=cache_lookup_ms,
                        llm_latency_ms=0.0,
                        cache_distance=cache_distance,
                        status="ok",
                    )
                )
                return QueryResponse(
                    request_id=request_id,
                    answer=cache_res.response,
                    route_taken="cache",
                    classifier_source="semantic_cache",
                    model_used="redis:8",
                    fallback_triggered=False,
                    tokens_in=0,
                    tokens_out=0,
                    tokens_estimated=cost.tokens_estimated,
                    shadow_cost_usd=round_display_usd(cost.shadow_cost_usd),
                    baseline_shadow_cost_usd=round_display_usd(cost.baseline_shadow_cost_usd),
                    saved_usd=round_display_usd(cost.saved_usd),
                    router_overhead_ms=cache_lookup_ms,
                    llm_latency_ms=0.0,
                    cache_distance=cache_distance,
                )

        # 2. Routage hybride Niveau 0 + Niveau 1.
        routing = await self._router.route(
            request.query,
            force_tier=request.force_tier,
        )
        total_overhead_ms = round(cache_lookup_ms + routing.router_overhead_ms, 2)
        target_tier: TierName = "complex" if routing.decision.tier == "complex" else "simple"
        classifier_source: ClassifierSource = routing.decision.classifier_source

        # 3. Respect explicite de max_budget_usd.
        system_prompt = self._build_system_prompt(request.catalog_context)
        if request.max_budget_usd is not None:
            budget_dec = Decimal(str(request.max_budget_usd))
            target_est = self._estimate_worst_case_usd(
                tier_name=target_tier,
                system_prompt=system_prompt,
                user_query=request.query,
            )
            if target_est > budget_dec:
                simple_est = self._estimate_worst_case_usd(
                    tier_name="simple",
                    system_prompt=system_prompt,
                    user_query=request.query,
                )
                if (
                    target_tier == "complex"
                    and request.force_tier is None
                    and simple_est <= budget_dec
                ):
                    target_tier = "simple"
                    classifier_source = "guardrail"
                else:
                    raise BudgetExceededError(
                        f"Budget max ({budget_dec:.6f} USD) insuffisant "
                        f"pour le coût plafond estimé ({min(target_est, simple_est):.6f} USD)."
                    )

        # 4. Appel LLM avec gestion de fallback multi-tiers / multi-providers.
        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=request.query),
        ]
        try:
            llm_res, executed_spec, fallback_triggered = await self._execute_with_fallback(
                tier_name=target_tier,
                messages=messages,
            )
        except LLMProviderError as exc:
            primary_model = self._registry.get_tier(target_tier).primary.model_id
            self._ledger.record(
                LedgerEvent(
                    request_id=request_id,
                    tenant_id=request.tenant_id,
                    route_taken=target_tier,
                    classifier_source=classifier_source,
                    requested_model=primary_model,
                    actual_model=primary_model,
                    fallback_triggered=True,
                    tokens_in=routing.n1_prompt_tokens,
                    tokens_out=routing.n1_completion_tokens,
                    reasoning_tokens=routing.n1_reasoning_tokens,
                    tokens_estimated=routing.n1_tokens_estimated,
                    real_cost_usd=Decimal("0"),
                    shadow_cost_usd=Decimal("0"),
                    baseline_shadow_cost_usd=Decimal("0"),
                    saved_usd=Decimal("0"),
                    router_overhead_ms=total_overhead_ms,
                    llm_latency_ms=0.0,
                    cache_distance=cache_distance,
                    error_origin=exc.error_origin,
                    status=_map_error_status(exc),
                )
            )
            raise

        # 5. Mise en cache (uniquement si non personnel, sans contexte custom/force).
        if bypass_reason is None and not routing.decision.bypass_cache:
            category = routing.cache_category or infer_cache_category(
                normalize_text(request.query),
                incoming_fp,
            )
            try:
                await self._cache.store(
                    prompt=request.query,
                    response=llm_res.content,
                    tenant_id=request.tenant_id,
                    category=category,
                    tokens_in=llm_res.prompt_tokens,
                    tokens_out=llm_res.completion_tokens,
                    original_model=llm_res.actual_model,
                )
            except Exception as exc:
                logger.warning("Échec écriture cache ignoré : %s", exc)

        # 6. Calcul FinOps exact (inclut les tokens du classifieur N1 si invoqué).
        main_cost = calculate_request_costs(
            route_taken=target_tier,
            registry=self._registry,
            tokens_in=llm_res.prompt_tokens,
            tokens_out=llm_res.completion_tokens,
            tokens_estimated=llm_res.tokens_estimated,
            is_free_execution=executed_spec.is_free_tier,
        )
        n1_shadow = Decimal("0")
        if routing.n1_invoked and (
            routing.n1_prompt_tokens > 0 or routing.n1_completion_tokens > 0
        ):
            n1_pricing = self._registry.get_tier("simple").shadow_pricing
            n1_shadow = compute_token_cost(
                tokens_in=routing.n1_prompt_tokens,
                tokens_out=routing.n1_completion_tokens,
                pricing=n1_pricing,
            )

        total_tokens_in = main_cost.tokens_in + routing.n1_prompt_tokens
        total_tokens_out = main_cost.tokens_out + routing.n1_completion_tokens
        total_reasoning = llm_res.reasoning_tokens + routing.n1_reasoning_tokens
        total_estimated = main_cost.tokens_estimated or routing.n1_tokens_estimated
        total_shadow = quantize_cost(main_cost.shadow_cost_usd + n1_shadow)
        total_real = main_cost.real_cost_usd if executed_spec.is_free_tier else total_shadow
        total_saved = quantize_cost(main_cost.baseline_shadow_cost_usd - total_shadow)

        self._ledger.record(
            LedgerEvent(
                request_id=request_id,
                tenant_id=request.tenant_id,
                route_taken=target_tier,
                classifier_source=classifier_source,
                requested_model=self._registry.get_tier(target_tier).primary.model_id,
                actual_model=llm_res.actual_model,
                fallback_triggered=fallback_triggered,
                tokens_in=total_tokens_in,
                tokens_out=total_tokens_out,
                reasoning_tokens=total_reasoning,
                tokens_estimated=total_estimated,
                real_cost_usd=total_real,
                shadow_cost_usd=total_shadow,
                baseline_shadow_cost_usd=main_cost.baseline_shadow_cost_usd,
                saved_usd=total_saved,
                router_overhead_ms=total_overhead_ms,
                llm_latency_ms=llm_res.latency_ms,
                cache_distance=cache_distance,
                status="ok",
            )
        )

        return QueryResponse(
            request_id=request_id,
            answer=llm_res.content,
            route_taken=target_tier,
            classifier_source=classifier_source,
            model_used=llm_res.actual_model,
            fallback_triggered=fallback_triggered,
            tokens_in=total_tokens_in,
            tokens_out=total_tokens_out,
            tokens_estimated=total_estimated,
            shadow_cost_usd=round_display_usd(total_shadow),
            baseline_shadow_cost_usd=round_display_usd(main_cost.baseline_shadow_cost_usd),
            saved_usd=round_display_usd(total_saved),
            router_overhead_ms=total_overhead_ms,
            llm_latency_ms=llm_res.latency_ms,
            cache_distance=cache_distance,
        )
