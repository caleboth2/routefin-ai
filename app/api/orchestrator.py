import asyncio
import hashlib
import math
import re
import time
import weakref
from dataclasses import dataclass
from decimal import Decimal

from app.cache.entities import EntityFingerprint, normalize_text
from app.cache.semantic_cache import EcommerceSemanticCache
from app.core.logging import get_logger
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
from app.providers.resilience import ResilientExecutor
from app.router.hybrid_router import HybridComplexityRouter, RoutingOutcome
from app.schemas.commerce import ClassifierSource, QueryRequest, QueryResponse

logger = get_logger(__name__)

# Marge prudente pour compenser la sous-estimation len/4 sur le français accentué.
FRENCH_TOKEN_SAFETY_FACTOR = 1.25
NON_RETRYABLE_PROVIDER_CODES = frozenset({400, 401, 402, 403})


class BudgetExceededError(ValueError):
    """Levée si max_budget_usd est inférieur au coût plafond du tier cible."""


@dataclass(frozen=True)
class _CacheAttempt:
    response: QueryResponse | None
    lookup_ms: float
    distance: float | None


def _map_error_status(exc: LLMProviderError) -> EventStatus:
    if exc.status_code == 429:
        return "rate_limited"
    if exc.status_code in (408, 504):
        return "timeout"
    return "error"


def _validate_target_tier(tier: str) -> TierName:
    if tier in ("simple", "complex"):
        return tier  # type: ignore[return-value]
    raise ValueError(f"Tier LLM inattendu retourné par le routeur : {tier!r}")


def _is_same_model(requested_model: str, actual_model: str) -> bool:
    """Compare deux identifiants sans masquer un retrait/ajout de suffixe :free."""
    return requested_model.strip().lower() == actual_model.strip().lower()


def _sanitize_version_tag(version: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", version.lower()).strip("_")


def _query_fingerprint(query: str) -> str:
    return hashlib.sha256(normalize_text(query).encode("utf-8")).hexdigest()[:12]


def _log_route_completed(
    *,
    request_id: str,
    tenant_id: str,
    query: str,
    route_taken: str,
    classifier_source: str,
    cache_distance: float | None,
    requested_model: str | None,
    actual_model: str | None,
    fallback_triggered: bool,
    error_origin: str | None,
    router_overhead_ms: float,
    llm_latency_ms: float,
    shadow_cost_usd: Decimal,
    tokens_in: int = 0,
    tokens_out: int = 0,
    tokens_estimated: bool = False,
    status: str = "ok",
) -> None:
    log_fn = logger.info if status == "ok" else logger.warning
    log_fn(
        "route_request_completed",
        request_id=request_id,
        tenant_id=tenant_id,
        query_len=len(query),
        query_sha256=_query_fingerprint(query),
        route_taken=route_taken,
        classifier_source=classifier_source,
        cache_distance=cache_distance,
        requested_model=requested_model,
        actual_model=actual_model,
        fallback_triggered=fallback_triggered,
        error_origin=error_origin,
        router_overhead_ms=router_overhead_ms,
        llm_latency_ms=llm_latency_ms,
        shadow_cost_usd=round_display_usd(shadow_cost_usd),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        tokens_estimated=tokens_estimated,
        status=status,
    )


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
        resilient_executor: ResilientExecutor | None = None,
        catalog_version: str | None = None,
    ) -> None:
        self._registry = registry
        self._cache = cache
        self._router = router
        self._providers = providers
        self._ledger = ledger
        self._catalog_system_prompt = catalog_system_prompt
        self._resilient_executor = resilient_executor
        self._catalog_version_tag = (
            _sanitize_version_tag(catalog_version) if catalog_version else None
        )
        # Verrous légers libérés par le GC pour éviter le cache stampede.
        self._inflight_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )

    def _cache_tenant_id(self, tenant_id: str) -> str:
        if not self._catalog_version_tag:
            return tenant_id
        return f"{tenant_id}__{self._catalog_version_tag}"

    def _get_inflight_lock(self, *, tenant_id: str, query: str) -> asyncio.Lock:
        raw_key = f"{self._cache_tenant_id(tenant_id)}::{normalize_text(query)}"
        digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:24]
        lock = self._inflight_locks.get(digest)
        if lock is None:
            lock = asyncio.Lock()
            self._inflight_locks[digest] = lock
        return lock

    def _resolve_bypass_reason(
        self,
        request: QueryRequest,
        incoming_fp: EntityFingerprint,
    ) -> str | None:
        if incoming_fp.is_personal_order:
            return "personal_order"
        if request.catalog_context is not None:
            # Empêche d'empoisonner le cache partagé avec un contexte custom.
            return "custom_catalog_context"
        if request.force_tier is not None:
            return "forced_tier"
        return None

    def _build_system_prompt(self, catalog_context: str | None) -> str:
        if not catalog_context:
            return self._catalog_system_prompt
        return (
            f"{self._catalog_system_prompt}\n\n"
            f"Contexte spécifique fourni par la requête :\n{catalog_context}"
        )

    def _estimate_worst_case_usd(
        self,
        *,
        tier_name: TierName,
        system_prompt: str,
        user_query: str,
    ) -> Decimal:
        tier_cfg = self._registry.get_tier(tier_name)
        raw_est_in = estimate_tokens(f"{system_prompt} {user_query}")
        safe_est_in = math.ceil(raw_est_in * FRENCH_TOKEN_SAFETY_FACTOR)
        return compute_token_cost(
            tokens_in=safe_est_in,
            tokens_out=tier_cfg.max_tokens_default,
            pricing=tier_cfg.shadow_pricing,
        )

    def _compute_n1_costs(
        self,
        routing: RoutingOutcome,
    ) -> tuple[Decimal, Decimal]:
        """Calcule (n1_shadow_usd, n1_real_usd) indépendamment du tier principal."""
        zero = quantize_cost(Decimal("0"))
        if not routing.n1_invoked or (
            routing.n1_prompt_tokens <= 0 and routing.n1_completion_tokens <= 0
        ):
            return zero, zero

        simple_tier = self._registry.get_tier("simple")
        n1_shadow = compute_token_cost(
            tokens_in=routing.n1_prompt_tokens,
            tokens_out=routing.n1_completion_tokens,
            pricing=simple_tier.shadow_pricing,
        )
        executed_spec = simple_tier.primary
        if routing.n1_actual_model:
            for spec in self._registry.iter_chain("simple"):
                if _is_same_model(spec.model_id, routing.n1_actual_model):
                    executed_spec = spec
                    break
        n1_real = zero if executed_spec.is_free_tier else n1_shadow
        return n1_shadow, n1_real

    async def _safe_record(self, event: LedgerEvent) -> None:
        """Persiste SQLite hors event loop sans faire tomber la réponse client."""
        try:
            await asyncio.to_thread(self._ledger.record, event)
        except Exception as exc:
            logger.error(
                "ledger_record_failed",
                request_id=event.request_id,
                route=event.route_taken,
                status=event.status,
                err=str(exc),
            )

    async def _try_cache_hit(
        self,
        request: QueryRequest,
        *,
        request_id: str,
        system_prompt: str,
        extra_wait_ms: float = 0.0,
    ) -> _CacheAttempt:
        """Lecture cache fail-open : une panne Redis dégrade vers un MISS."""
        try:
            cache_res = await self._cache.lookup(
                prompt=request.query,
                tenant_id=self._cache_tenant_id(request.tenant_id),
                category=None,
            )
        except Exception as exc:
            logger.warning(
                "cache_lookup_failed request_id=%s err=%s",
                request_id,
                exc,
            )
            return _CacheAttempt(
                response=None,
                lookup_ms=round(extra_wait_ms, 2),
                distance=None,
            )

        lookup_ms = round(cache_res.lookup_latency_ms + extra_wait_ms, 2)
        if not (cache_res.hit and cache_res.response):
            return _CacheAttempt(
                response=None,
                lookup_ms=lookup_ms,
                distance=cache_res.distance,
            )

        has_meta_tokens = cache_res.avoided_tokens_in > 0 or cache_res.avoided_tokens_out > 0
        cost = calculate_request_costs(
            route_taken="cache",
            registry=self._registry,
            avoided_tokens_in=(cache_res.avoided_tokens_in if has_meta_tokens else None),
            avoided_tokens_out=(cache_res.avoided_tokens_out if has_meta_tokens else None),
            # Inclut le prompt système pour ne pas sous-estimer la baseline évitée.
            prompt_text=f"{system_prompt}\n{request.query}",
            response_text=cache_res.response,
        )
        await self._safe_record(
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
                router_overhead_ms=lookup_ms,
                llm_latency_ms=0.0,
                cache_distance=cache_res.distance,
                status="ok",
            )
        )
        _log_route_completed(
            request_id=request_id,
            tenant_id=request.tenant_id,
            query=request.query,
            route_taken="cache",
            classifier_source="semantic_cache",
            cache_distance=cache_res.distance,
            requested_model=cache_res.original_model,
            actual_model="redis:8",
            fallback_triggered=False,
            error_origin=None,
            router_overhead_ms=lookup_ms,
            llm_latency_ms=0.0,
            shadow_cost_usd=cost.shadow_cost_usd,
            tokens_estimated=cost.tokens_estimated,
            status="ok",
        )
        return _CacheAttempt(
            response=QueryResponse(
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
                router_overhead_ms=lookup_ms,
                llm_latency_ms=0.0,
                cache_distance=cache_res.distance,
            ),
            lookup_ms=lookup_ms,
            distance=cache_res.distance,
        )

    def _validate_pre_routing_budget(
        self,
        request: QueryRequest,
        *,
        budget_dec: Decimal | None,
        system_prompt: str,
    ) -> None:
        """Rejette un budget insuffisant avant de gaspiller un appel classifieur N1."""
        if budget_dec is None:
            return
        min_tier: TierName = request.force_tier or "simple"
        floor_est = self._estimate_worst_case_usd(
            tier_name=min_tier,
            system_prompt=system_prompt,
            user_query=request.query,
        )
        if floor_est > budget_dec:
            raise BudgetExceededError(
                f"Budget max ({budget_dec:.6f} USD) insuffisant "
                f"pour le coût plafond estimé ({floor_est:.6f} USD)."
            )

    def _apply_post_routing_budget(
        self,
        request: QueryRequest,
        *,
        budget_dec: Decimal | None,
        target_tier: TierName,
        classifier_source: ClassifierSource,
        system_prompt: str,
    ) -> tuple[TierName, ClassifierSource, bool]:
        if budget_dec is None or target_tier != "complex":
            return target_tier, classifier_source, False

        complex_est = self._estimate_worst_case_usd(
            tier_name="complex",
            system_prompt=system_prompt,
            user_query=request.query,
        )
        if complex_est <= budget_dec:
            return target_tier, classifier_source, False

        if request.force_tier is not None:
            raise BudgetExceededError(
                f"Budget max ({budget_dec:.6f} USD) insuffisant "
                f"pour le tier forcé 'complex' ({complex_est:.6f} USD)."
            )
        # Rétrogradation : ne devra jamais être stockée dans le cache partagé.
        return "simple", "guardrail", True

    def _collect_contiguous_openrouter_fallbacks(
        self,
        chain: list[ModelSpec],
        start_idx: int,
        handled_indices: set[int],
    ) -> list[str]:
        """Regroupe uniquement les fallbacks OpenRouter contigus.

        Respecte strictement l'ordre de priorité déclaré dans models.yaml
        (ne saute jamais par-dessus un provider intermédiaire comme Groq).
        """
        fallbacks: list[str] = []
        idx = start_idx + 1
        while idx < len(chain) and chain[idx].provider == "openrouter":
            handled_indices.add(idx)
            candidate = chain[idx]
            blocked = (
                self._resilient_executor is not None
                and self._resilient_executor.is_blocked(
                    provider=candidate.provider,
                    model_id=candidate.model_id,
                )
                is not None
            )
            if not blocked and len(fallbacks) < 3:
                fallbacks.append(candidate.model_id)
            idx += 1
        return fallbacks

    async def _execute_with_fallback(
        self,
        *,
        tier_name: TierName,
        messages: list[ChatMessage],
        request_id: str,
    ) -> tuple[LLMResult, ModelSpec, bool]:
        tier_cfg = self._registry.get_tier(tier_name)
        chain = self._registry.iter_chain(tier_name)
        handled_indices: set[int] = set()
        dead_providers: set[str] = set()
        last_error: LLMProviderError | None = None
        last_blocked_reason: str | None = None
        last_blocked_provider: str | None = None

        for idx, spec in enumerate(chain):
            if idx in handled_indices or spec.provider in dead_providers:
                continue

            provider = self._providers.get(spec.provider)
            if provider is None:
                continue

            if self._resilient_executor is not None:
                blocked = self._resilient_executor.is_blocked(
                    provider=spec.provider,
                    model_id=spec.model_id,
                )
                if blocked is not None:
                    if last_blocked_reason is None:
                        last_blocked_reason = blocked
                        last_blocked_provider = spec.provider
                    continue

            fallback_models: list[str] | None = None
            batch_indices: set[int] = set()
            if spec.provider == "openrouter":
                collected = self._collect_contiguous_openrouter_fallbacks(
                    chain,
                    idx,
                    batch_indices,
                )
                handled_indices.update(batch_indices)
                fallback_models = collected or None

            async def _invoke(
                _provider: BaseLLMProvider = provider,
                _spec: ModelSpec = spec,
                _fallbacks: list[str] | None = fallback_models,
            ) -> LLMResult:
                return await _provider.generate(
                    messages=messages,
                    model_id=_spec.model_id,
                    temperature=0.0,
                    max_tokens=tier_cfg.max_tokens_default,
                    fallback_models=_fallbacks,
                )

            try:
                if self._resilient_executor is not None:
                    result = await self._resilient_executor.call(
                        provider=spec.provider,
                        model_id=spec.model_id,
                        operation=_invoke,
                    )
                else:
                    result = await _invoke()
            except LLMProviderError as exc:
                last_error = exc
                logger.warning(
                    "provider_attempt_failed",
                    request_id=request_id,
                    tier=tier_name,
                    provider=spec.provider,
                    model=spec.model_id,
                    status=exc.status_code,
                    kind=exc.rate_limit_kind,
                    finish_reason=exc.finish_reason,
                    err=str(exc),
                )
                if exc.finish_reason == "length" and batch_indices:
                    handled_indices.difference_update(batch_indices)
                if (
                    exc.status_code in NON_RETRYABLE_PROVIDER_CODES
                    or exc.rate_limit_kind == "client_daily"
                ):
                    dead_providers.add(spec.provider)
                continue

            model_changed = not _is_same_model(
                result.requested_model,
                result.actual_model,
            )
            fallback_triggered = idx > 0 or model_changed
            return result, spec, fallback_triggered

        if last_error is not None:
            raise last_error
        if last_blocked_reason == "daily_quota_open":
            raise LLMProviderError(
                f"Quota quotidien épuisé pour le tier '{tier_name}'.",
                provider=last_blocked_provider or "none",
                status_code=429,
                error_origin="client",
                rate_limit_kind="client_daily",
                retryable=False,
            )
        if last_blocked_reason == "model_circuit_open":
            raise LLMProviderError(
                f"Tous les modèles disponibles sont en circuit ouvert pour le tier '{tier_name}'.",
                provider=last_blocked_provider or "none",
                status_code=503,
                error_origin="provider",
                retryable=False,
            )
        raise LLMProviderError(
            f"Aucun provider disponible pour le tier '{tier_name}'.",
            provider="none",
            status_code=503,
            retryable=False,
        )

    async def _store_in_cache(
        self,
        *,
        request_id: str,
        request: QueryRequest,
        response_text: str,
        category: str,
        llm_res: LLMResult,
    ) -> None:
        try:
            await self._cache.store(
                prompt=request.query,
                response=response_text,
                tenant_id=self._cache_tenant_id(request.tenant_id),
                category=category,
                tokens_in=llm_res.prompt_tokens,
                tokens_out=llm_res.completion_tokens,
                original_model=llm_res.actual_model,
            )
        except Exception as exc:
            logger.warning(
                "cache_store_failed request_id=%s err=%s",
                request_id,
                exc,
            )

    async def _run_uncached(
        self,
        request: QueryRequest,
        *,
        request_id: str,
        bypass_reason: str | None,
        system_prompt: str,
        budget_dec: Decimal | None,
        cache_lookup_ms: float,
        cache_distance: float | None,
    ) -> QueryResponse:
        # 1. Routage hybride Niveau 0 + Niveau 1.
        routing = await self._router.route(
            request.query,
            force_tier=request.force_tier,
        )
        total_overhead_ms = round(cache_lookup_ms + routing.router_overhead_ms, 2)
        target_tier = _validate_target_tier(routing.decision.tier)
        classifier_source: ClassifierSource = routing.decision.classifier_source
        n1_shadow, n1_real = self._compute_n1_costs(routing)

        # 2. Garde-fou budget post-routage (sans empoisonner le cache).
        try:
            target_tier, classifier_source, downgraded_by_budget = self._apply_post_routing_budget(
                request,
                budget_dec=budget_dec,
                target_tier=target_tier,
                classifier_source=classifier_source,
                system_prompt=system_prompt,
            )
        except BudgetExceededError:
            if routing.n1_invoked:
                await self._safe_record(
                    LedgerEvent(
                        request_id=request_id,
                        tenant_id=request.tenant_id,
                        route_taken=target_tier,
                        classifier_source=classifier_source,
                        requested_model=routing.n1_requested_model,
                        actual_model=routing.n1_actual_model or "budget_guardrail",
                        fallback_triggered=False,
                        tokens_in=routing.n1_prompt_tokens,
                        tokens_out=routing.n1_completion_tokens,
                        reasoning_tokens=routing.n1_reasoning_tokens,
                        tokens_estimated=routing.n1_tokens_estimated,
                        real_cost_usd=n1_real,
                        shadow_cost_usd=n1_shadow,
                        baseline_shadow_cost_usd=Decimal("0"),
                        saved_usd=quantize_cost(-n1_shadow),
                        router_overhead_ms=total_overhead_ms,
                        llm_latency_ms=0.0,
                        cache_distance=cache_distance,
                        error_origin="budget_guardrail",
                        status="error",
                    )
                )
            _log_route_completed(
                request_id=request_id,
                tenant_id=request.tenant_id,
                query=request.query,
                route_taken=target_tier,
                classifier_source=classifier_source,
                cache_distance=cache_distance,
                requested_model=routing.n1_requested_model,
                actual_model=routing.n1_actual_model,
                fallback_triggered=False,
                error_origin="budget_guardrail",
                router_overhead_ms=total_overhead_ms,
                llm_latency_ms=0.0,
                shadow_cost_usd=n1_shadow,
                tokens_in=routing.n1_prompt_tokens,
                tokens_out=routing.n1_completion_tokens,
                tokens_estimated=routing.n1_tokens_estimated,
                status="error",
            )
            raise

        # 3. Appel LLM avec résilience et fallback ordonné.
        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=request.query),
        ]
        try:
            llm_res, executed_spec, fallback_triggered = await self._execute_with_fallback(
                tier_name=target_tier,
                messages=messages,
                request_id=request_id,
            )
        except LLMProviderError as exc:
            primary_model = self._registry.get_tier(target_tier).primary.model_id
            await self._safe_record(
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
                    real_cost_usd=n1_real,
                    shadow_cost_usd=n1_shadow,
                    baseline_shadow_cost_usd=Decimal("0"),
                    saved_usd=quantize_cost(-n1_shadow),
                    router_overhead_ms=total_overhead_ms,
                    llm_latency_ms=0.0,
                    cache_distance=cache_distance,
                    error_origin=exc.error_origin,
                    status=_map_error_status(exc),
                )
            )
            _log_route_completed(
                request_id=request_id,
                tenant_id=request.tenant_id,
                query=request.query,
                route_taken=target_tier,
                classifier_source=classifier_source,
                cache_distance=cache_distance,
                requested_model=primary_model,
                actual_model=primary_model,
                fallback_triggered=True,
                error_origin=exc.error_origin,
                router_overhead_ms=total_overhead_ms,
                llm_latency_ms=0.0,
                shadow_cost_usd=n1_shadow,
                tokens_in=routing.n1_prompt_tokens,
                tokens_out=routing.n1_completion_tokens,
                tokens_estimated=routing.n1_tokens_estimated,
                status=_map_error_status(exc),
            )
            raise

        # 4. Mise en cache (uniquement si réponse non dégradée et non personnelle).
        can_store_cache = (
            bypass_reason is None and not routing.decision.bypass_cache and not downgraded_by_budget
        )
        if can_store_cache:
            await self._store_in_cache(
                request_id=request_id,
                request=request,
                response_text=llm_res.content,
                category=routing.cache_category,
                llm_res=llm_res,
            )

        # 5. Comptabilité FinOps exacte (N1 valorisé indépendamment du principal).
        main_cost = calculate_request_costs(
            route_taken=target_tier,
            registry=self._registry,
            tokens_in=llm_res.prompt_tokens,
            tokens_out=llm_res.completion_tokens,
            tokens_estimated=llm_res.tokens_estimated,
            is_free_execution=executed_spec.is_free_tier,
        )
        total_tokens_in = main_cost.tokens_in + routing.n1_prompt_tokens
        total_tokens_out = main_cost.tokens_out + routing.n1_completion_tokens
        total_reasoning = llm_res.reasoning_tokens + routing.n1_reasoning_tokens
        total_estimated = main_cost.tokens_estimated or routing.n1_tokens_estimated
        total_shadow = quantize_cost(main_cost.shadow_cost_usd + n1_shadow)
        total_real = quantize_cost(main_cost.real_cost_usd + n1_real)
        total_saved = quantize_cost(main_cost.baseline_shadow_cost_usd - total_shadow)

        await self._safe_record(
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
        _log_route_completed(
            request_id=request_id,
            tenant_id=request.tenant_id,
            query=request.query,
            route_taken=target_tier,
            classifier_source=classifier_source,
            cache_distance=cache_distance,
            requested_model=self._registry.get_tier(target_tier).primary.model_id,
            actual_model=llm_res.actual_model,
            fallback_triggered=fallback_triggered,
            error_origin=None,
            router_overhead_ms=total_overhead_ms,
            llm_latency_ms=llm_res.latency_ms,
            shadow_cost_usd=total_shadow,
            tokens_in=total_tokens_in,
            tokens_out=total_tokens_out,
            tokens_estimated=total_estimated,
            status="ok",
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

    async def handle_query(
        self,
        request: QueryRequest,
        *,
        request_id: str,
    ) -> QueryResponse:
        incoming_fp = self._cache.fingerprint(request.query)
        bypass_reason = self._resolve_bypass_reason(request, incoming_fp)
        system_prompt = self._build_system_prompt(request.catalog_context)
        budget_dec = (
            Decimal(str(request.max_budget_usd)) if request.max_budget_usd is not None else None
        )

        # Rejette immédiatement un budget impossible sans appeler Redis ni N1.
        try:
            self._validate_pre_routing_budget(
                request,
                budget_dec=budget_dec,
                system_prompt=system_prompt,
            )
        except BudgetExceededError:
            _log_route_completed(
                request_id=request_id,
                tenant_id=request.tenant_id,
                query=request.query,
                route_taken="rejected",
                classifier_source="guardrail",
                cache_distance=None,
                requested_model=None,
                actual_model=None,
                fallback_triggered=False,
                error_origin="budget_guardrail",
                router_overhead_ms=0.0,
                llm_latency_ms=0.0,
                shadow_cost_usd=Decimal("0"),
                status="error",
            )
            raise

        if bypass_reason is not None:
            return await self._run_uncached(
                request,
                request_id=request_id,
                bypass_reason=bypass_reason,
                system_prompt=system_prompt,
                budget_dec=budget_dec,
                cache_lookup_ms=0.0,
                cache_distance=None,
            )

        # Singleflight : sérialise uniquement les requêtes identiques concurrentes.
        lock = self._get_inflight_lock(
            tenant_id=request.tenant_id,
            query=request.query,
        )
        wait_started = time.perf_counter()
        async with lock:
            wait_ms = (time.perf_counter() - wait_started) * 1000
            cache_attempt = await self._try_cache_hit(
                request,
                request_id=request_id,
                system_prompt=system_prompt,
                extra_wait_ms=wait_ms,
            )
            if cache_attempt.response is not None:
                return cache_attempt.response

            return await self._run_uncached(
                request,
                request_id=request_id,
                bypass_reason=None,
                system_prompt=system_prompt,
                budget_dec=budget_dec,
                cache_lookup_ms=cache_attempt.lookup_ms,
                cache_distance=cache_attempt.distance,
            )
