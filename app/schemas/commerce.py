from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RouteTier = Literal["cache", "simple", "complex"]
LLMTargetTier = Literal["simple", "complex"]
ClassifierSource = Literal[
    "guardrail",
    "semantic_cache",
    "heuristic_n0",
    "llm_n1",
    "forced",
    "fallback",
]
ProductCategory = Literal[
    "smartphone",
    "laptop",
    "audio",
    "ecran",
    "maison",
    "accessoire",
]


class CatalogProduct(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sku: str = Field(pattern=r"^[A-Z]{2,5}-\d{3,5}$")
    name: str = Field(min_length=2, max_length=120)
    brand: str = Field(min_length=1, max_length=60)
    category: ProductCategory
    price_eur: float = Field(gt=0.0)
    stock_qty: int = Field(ge=0)
    warranty_months: int = Field(ge=0, le=60)
    weight_kg: float = Field(gt=0.0)
    specs: dict[str, str | int | float | bool]
    highlights: list[str] = Field(min_length=1)


class ShippingZone(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    zone: str = Field(min_length=2, max_length=80)
    standard_days: str = Field(min_length=2, max_length=60)
    standard_fee_eur: float = Field(ge=0.0)
    free_shipping_threshold_eur: float | None = Field(default=None, gt=0.0)
    express_days: str | None = Field(default=None, max_length=60)
    express_fee_eur: float | None = Field(default=None, ge=0.0)


class ReturnPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    window_days: int = Field(gt=0, le=365)
    return_shipping_paid_by: Literal["merchant", "customer", "depends_on_reason"]
    restocking_fee_pct: float = Field(ge=0.0, le=100.0)
    opened_box_allowed: bool
    partial_refund_rules: str = Field(min_length=10)


class CatalogPolicies(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    shipping_zones: list[ShippingZone] = Field(min_length=1)
    returns: ReturnPolicy
    payment_methods: list[str] = Field(min_length=1)
    support_hours: str = Field(min_length=5)
    warranty_standard_months: int = Field(ge=12, le=60)


class EcommerceCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    catalog_version: str = Field(min_length=3, max_length=40)
    currency: Literal["EUR"] = "EUR"
    updated_at: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    products: list[CatalogProduct] = Field(min_length=1)
    policies: CatalogPolicies

    @model_validator(mode="after")
    def validate_unique_skus(self) -> "EcommerceCatalog":
        skus = [product.sku for product in self.products]
        if len(skus) != len(set(skus)):
            raise ValueError("Les SKU du catalogue doivent être uniques.")
        return self


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=2, max_length=2000)
    tenant_id: str = Field(default="shop_fr_demo", pattern=r"^[a-z0-9_-]{3,40}$")
    catalog_context: str | None = Field(default=None, max_length=4000)
    force_tier: LLMTargetTier | None = None
    max_budget_usd: float | None = Field(default=None, gt=0.0, le=1.0)


class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tier: RouteTier
    reason: str = Field(min_length=3, max_length=240)
    classifier_source: ClassifierSource
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    bypass_cache: bool = False


class QueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=4)
    answer: str
    route_taken: RouteTier
    classifier_source: ClassifierSource
    model_used: str
    fallback_triggered: bool = False
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    tokens_estimated: bool = False
    shadow_cost_usd: float = Field(ge=0.0)
    baseline_shadow_cost_usd: float = Field(ge=0.0)
    saved_usd: float
    router_overhead_ms: float = Field(ge=0.0)
    llm_latency_ms: float = Field(ge=0.0)
    cache_distance: float | None = Field(default=None, ge=0.0, le=2.0)
