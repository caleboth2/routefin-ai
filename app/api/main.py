import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from app.api.dependencies import AppContainer, aclose_container, build_container
from app.api.middleware import RequestContextMiddleware
from app.api.orchestrator import BudgetExceededError
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.finops.calculator import round_display_usd
from app.providers.base import LLMProviderError
from app.schemas.api import CacheClearResponse, FinOpsMetricsResponse, HealthResponse
from app.schemas.commerce import QueryRequest, QueryResponse


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


ContainerDep = Annotated[AppContainer, Depends(get_container)]


def verify_admin_access(
    container: ContainerDep,
    x_admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None,
) -> None:
    configured = container.settings.admin_api_key
    if container.settings.has_valid_key(configured):
        expected = configured.get_secret_value()  # type: ignore[union-attr]
        if not x_admin_key or not hmac.compare_digest(x_admin_key, expected):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="En-tête X-Admin-Key manquant ou invalide.",
            )
        return
    if container.settings.app_env == "prod":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="ADMIN_API_KEY requis en production pour DELETE /v1/cache.",
        )


def create_app(injected_container: AppContainer | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if injected_container is not None:
            app.state.container = injected_container
            yield
            return

        settings = get_settings()
        configure_logging(
            log_format=settings.log_format,
            app_env=settings.app_env,
            log_level=settings.log_level,
        )
        container = await build_container(settings)
        app.state.container = container
        try:
            yield
        finally:
            await aclose_container(container)

    application = FastAPI(
        title="routefin-ai",
        description=(
            "Routeur LLM multi-modèles orienté FinOps pour l'e-commerce "
            "(cache sémantique Redis 8 + garde-fou d'entités, routage hybride "
            "et Ledger Shadow Pricing)."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(RequestContextMiddleware)

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["Ops"],
    )
    async def health(container: ContainerDep) -> HealthResponse | JSONResponse:
        redis_ok = False
        try:
            redis_ok = bool(await container.redis_client.ping())
        except Exception:
            redis_ok = False

        payload = HealthResponse(
            status="ok" if redis_ok else "degraded",
            redis="connected" if redis_ok else "unreachable",
            provider_mode=container.settings.provider_mode,
            strict_free_only=container.registry.strict_free_only,
            registry_version=container.registry.registry_version,
            cache_threshold=container.settings.cache_distance_threshold,
            catalog_products=len(container.catalog.products),
        )
        if not redis_ok:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )
        return payload

    @application.post(
        "/v1/chat/route",
        response_model=QueryResponse,
        tags=["Router"],
    )
    async def route_chat(
        payload: QueryRequest,
        request: Request,
        container: ContainerDep,
    ) -> QueryResponse:
        request_id = getattr(request.state, "request_id", None) or f"req-{uuid4().hex[:12]}"
        try:
            return await container.pipeline.handle_query(
                payload,
                request_id=request_id,
            )
        except BudgetExceededError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except LLMProviderError as exc:
            http_status = status.HTTP_502_BAD_GATEWAY
            if exc.status_code == 429:
                http_status = status.HTTP_429_TOO_MANY_REQUESTS
            elif exc.status_code in (408, 504):
                http_status = status.HTTP_504_GATEWAY_TIMEOUT
            raise HTTPException(
                status_code=http_status,
                detail=str(exc),
            ) from exc

    @application.get(
        "/v1/metrics/finops",
        response_model=FinOpsMetricsResponse,
        tags=["FinOps"],
    )
    async def get_finops_metrics(
        container: ContainerDep,
        tenant_id: Annotated[
            str | None,
            Query(pattern=r"^[a-z0-9_-]{3,40}$"),
        ] = None,
    ) -> FinOpsMetricsResponse:
        summary = container.ledger.summarize(tenant_id=tenant_id)
        return FinOpsMetricsResponse(
            total_requests=summary.total_requests,
            successful_requests=summary.successful_requests,
            error_requests=summary.error_requests,
            cache_hits=summary.cache_hits,
            simple_requests=summary.simple_requests,
            complex_requests=summary.complex_requests,
            cache_hit_rate=summary.cache_hit_rate,
            pct_simple=summary.pct_simple,
            pct_complex=summary.pct_complex,
            fallback_count=summary.fallback_count,
            estimated_token_events=summary.estimated_token_events,
            total_tokens_in=summary.total_tokens_in,
            total_tokens_out=summary.total_tokens_out,
            total_reasoning_tokens=summary.total_reasoning_tokens,
            total_real_cost_usd=round_display_usd(summary.total_real_cost_usd),
            total_shadow_cost_usd=round_display_usd(summary.total_shadow_cost_usd),
            total_baseline_shadow_cost_usd=round_display_usd(
                summary.total_baseline_shadow_cost_usd
            ),
            saved_usd=round_display_usd(summary.total_saved_usd),
            saved_pct=summary.total_saved_pct,
            p50_ms=summary.p50_ms,
            p95_ms=summary.p95_ms,
            router_overhead_p50_ms=summary.router_overhead_p50_ms,
            router_overhead_p95_ms=summary.router_overhead_p95_ms,
            llm_latency_p50_ms=summary.llm_latency_p50_ms,
            llm_latency_p95_ms=summary.llm_latency_p95_ms,
        )

    @application.delete(
        "/v1/cache",
        response_model=CacheClearResponse,
        dependencies=[Depends(verify_admin_access)],
        tags=["Admin"],
    )
    async def clear_cache(container: ContainerDep) -> CacheClearResponse:
        await container.cache.clear()
        return CacheClearResponse(status="cleared", cache_name=container.cache_name)

    return application


app = create_app()
