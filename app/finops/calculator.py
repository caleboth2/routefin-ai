from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.finops.registry import ModelRegistry, ShadowPricing, TierName
from app.providers.base import estimate_tokens

ONE_MILLION = Decimal("1000000")
COST_PRECISION = Decimal("0.000000001")  # 9 décimales (nano-USD)
DISPLAY_PRECISION = Decimal("0.000001")  # 6 décimales (micro-USD)

RouteTaken = Literal["cache", "simple", "complex"]


class CostBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    tokens_estimated: bool = False
    avoided_tokens_in: int = Field(default=0, ge=0)
    avoided_tokens_out: int = Field(default=0, ge=0)
    real_cost_usd: Decimal = Field(ge=Decimal("0"))
    shadow_cost_usd: Decimal = Field(ge=Decimal("0"))
    baseline_shadow_cost_usd: Decimal = Field(ge=Decimal("0"))
    saved_usd: Decimal


def quantize_cost(value: Decimal, precision: Decimal = COST_PRECISION) -> Decimal:
    return value.quantize(precision, rounding=ROUND_HALF_UP)


def format_cost_str(value: Decimal) -> str:
    return f"{quantize_cost(value):.9f}"


def compute_token_cost(
    *,
    tokens_in: int,
    tokens_out: int,
    pricing: ShadowPricing,
) -> Decimal:
    """Calcule (tokens_in / 1e6) * price_in + (tokens_out / 1e6) * price_out.

    Note : sur OpenRouter/OpenAI, completion_tokens inclut déjà reasoning_tokens.
    Ne jamais les additionner une seconde fois.
    """
    if tokens_in < 0 or tokens_out < 0:
        raise ValueError("Le nombre de tokens ne peut pas être négatif.")
    in_cost = (Decimal(tokens_in) / ONE_MILLION) * pricing.input_usd_per_1m
    out_cost = (Decimal(tokens_out) / ONE_MILLION) * pricing.output_usd_per_1m
    return quantize_cost(in_cost + out_cost)


def calculate_request_costs(
    *,
    route_taken: RouteTaken,
    registry: ModelRegistry,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    tokens_estimated: bool = False,
    is_free_execution: bool = True,
    prompt_text: str | None = None,
    response_text: str | None = None,
    avoided_tokens_in: int | None = None,
    avoided_tokens_out: int | None = None,
) -> CostBreakdown:
    """Calcule coût réel, coût shadow optimisé et coût shadow baseline.

    Pour un cache hit :
    - real_cost_usd = 0 et shadow_cost_usd = 0 (aucun appel LLM effectué).
    - baseline_shadow_cost_usd est calculé sur les tokens évités (stockés avec
      l'entrée en cache ou estimés depuis prompt_text / response_text).
    """
    baseline_pricing = registry.get_tier(registry.baseline_tier).shadow_pricing

    if route_taken == "cache":
        est_flag = tokens_estimated
        if avoided_tokens_in is not None and avoided_tokens_out is not None:
            b_in = avoided_tokens_in
            b_out = avoided_tokens_out
        else:
            b_in = estimate_tokens(prompt_text or "")
            b_out = estimate_tokens(response_text or "")
            est_flag = True

        baseline_cost = compute_token_cost(
            tokens_in=b_in,
            tokens_out=b_out,
            pricing=baseline_pricing,
        )
        zero = quantize_cost(Decimal("0"))
        return CostBreakdown(
            tokens_in=0,
            tokens_out=0,
            tokens_estimated=est_flag,
            avoided_tokens_in=b_in,
            avoided_tokens_out=b_out,
            real_cost_usd=zero,
            shadow_cost_usd=zero,
            baseline_shadow_cost_usd=baseline_cost,
            saved_usd=baseline_cost,
        )

    tier_name: TierName = route_taken
    est_flag = tokens_estimated
    if tokens_in is None or tokens_out is None:
        in_count = tokens_in if tokens_in is not None else estimate_tokens(prompt_text or "")
        out_count = tokens_out if tokens_out is not None else estimate_tokens(response_text or "")
        est_flag = True
    else:
        in_count = tokens_in
        out_count = tokens_out

    tier_pricing = registry.get_tier(tier_name).shadow_pricing
    shadow_cost = compute_token_cost(
        tokens_in=in_count,
        tokens_out=out_count,
        pricing=tier_pricing,
    )
    baseline_cost = compute_token_cost(
        tokens_in=in_count,
        tokens_out=out_count,
        pricing=baseline_pricing,
    )
    real_cost = quantize_cost(Decimal("0")) if is_free_execution else shadow_cost
    saved = quantize_cost(baseline_cost - shadow_cost)

    return CostBreakdown(
        tokens_in=in_count,
        tokens_out=out_count,
        tokens_estimated=est_flag,
        avoided_tokens_in=0,
        avoided_tokens_out=0,
        real_cost_usd=real_cost,
        shadow_cost_usd=shadow_cost,
        baseline_shadow_cost_usd=baseline_cost,
        saved_usd=saved,
    )


def round_display_usd(value: Decimal) -> float:
    return float(value.quantize(DISPLAY_PRECISION, rounding=ROUND_HALF_UP))
