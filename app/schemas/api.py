from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    redis: Literal["connected", "unreachable"]
    provider_mode: Literal["mock", "live"]
    strict_free_only: bool
    registry_version: str
    cache_threshold: float = Field(gt=0.0, lt=1.0)
    catalog_products: int = Field(ge=0)


class FinOpsMetricsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_requests: int = Field(ge=0)
    successful_requests: int = Field(ge=0)
    error_requests: int = Field(ge=0)
    cache_hits: int = Field(ge=0)
    simple_requests: int = Field(ge=0)
    complex_requests: int = Field(ge=0)
    cache_hit_rate: float = Field(ge=0.0, le=100.0)
    pct_simple: float = Field(ge=0.0, le=100.0)
    pct_complex: float = Field(ge=0.0, le=100.0)
    fallback_count: int = Field(ge=0)
    estimated_token_events: int = Field(ge=0)
    total_tokens_in: int = Field(ge=0)
    total_tokens_out: int = Field(ge=0)
    total_reasoning_tokens: int = Field(ge=0)
    total_real_cost_usd: float = Field(ge=0.0)
    total_shadow_cost_usd: float = Field(ge=0.0)
    total_baseline_shadow_cost_usd: float = Field(ge=0.0)
    saved_usd: float
    saved_pct: float
    p50_ms: float = Field(ge=0.0)
    p95_ms: float = Field(ge=0.0)
    router_overhead_p50_ms: float = Field(ge=0.0)
    router_overhead_p95_ms: float = Field(ge=0.0)
    llm_latency_p50_ms: float = Field(ge=0.0)
    llm_latency_p95_ms: float = Field(ge=0.0)


class CacheClearResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["cleared"]
    cache_name: str
