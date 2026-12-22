import asyncio
import re
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.cache.entities import (
    DEFAULT_BRANDS,
    EntityFingerprint,
    extract_entities,
    normalize_text,
)
from app.finops.registry import TierName
from app.providers.base import BaseLLMProvider, ChatMessage, LLMProviderError
from app.schemas.commerce import LLMTargetTier, RouteDecision

CacheCategory = Literal["policy", "catalog", "general"]

CLASSIFIER_SYSTEM_PROMPT = (
    "Tu es un classifieur de complexité pour un support e-commerce francophone. "
    "Classe la requête utilisateur en exactement un tier :\n"
    "- 'simple' : FAQ factuelle directe (horaires, livraison, retours standards, "
    "paiement, prix, stock ou garantie d'un seul produit, statut de commande).\n"
    "- 'complex' : comparaison multi-produits, recommandation sous contraintes ou "
    "budget, calcul de remboursement partiel/remise, litige SAV, compatibilité "
    "technique détaillée ou demande multi-étapes.\n"
    "Réponds uniquement selon le schéma JSON demandé."
)

STRONG_COMPLEX_PATTERNS: tuple[tuple[str, str], ...] = (
    ("comparison", r"\b(?:compar(?:e|er|ez|atif|aison)|versus|vs|face a)\b"),
    (
        "dispute",
        r"\b(?:litige|reclamation|mise en demeure|defectueux|endommage|manquant)\b",
    ),
    (
        "partial_refund",
        r"\b(?:remboursement partiel|decote|prorata|deduction|indemnis\w*)\b",
    ),
    (
        "calculation",
        r"\b(?:calcul(?:e|er|ez)?|total exact|combien dois-je|montant net|"
        r"remise cumulee)\b",
    ),
    (
        "multi_criteria",
        r"\b(?:contraintes?|criteres?|compromis|arbitrage|tableau comparatif)\b",
    ),
    (
        "drafting",
        r"\b(?:redige(?:r|z)?|email de reclamation|courrier|argumente(?:e|r|z)?)\b",
    ),
)

MODERATE_COMPLEX_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        "budget",
        r"\b(?:budget|maximum|max|ne depasse pas|en dessous de|moins de)\b",
    ),
    (
        "recommendation",
        r"\b(?:recommand(?:e|er|ez)|conseill(?:e|er|ez)|meilleur|ideal|"
        r"lequel choisir|quel.{0,20}choisir)\b",
    ),
    (
        "difference",
        r"\b(?:difference|avantages?|inconvenients?|pour et contre|hesite)\b",
    ),
    (
        "compatibility",
        r"\b(?:compatible|compatibilite|fonctionne.{0,15}avec|branche(?:r)? sur|"
        r"alimenter)\b",
    ),
    (
        "custom_use",
        r"\b(?:teletravail|montage video|voyage|batterie|autonomie|"
        r"usage pro|etudiant)\b",
    ),
    (
        "exception_rule",
        r"\b(?:douane|dedouanement|hors ue|sans emballage|deja ouvert|"
        r"frais de port initiaux)\b",
    ),
    (
        "multi_step",
        r"\b(?:puis(?!\s*-\s*je\b)|et aussi|en plus|en tenant compte|"
        r"sachant que|si je retourne)\b",
    ),
)

SIMPLE_FAQ_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        "shipping_faq",
        r"\b(?:delais? de livraison|frais de livraison|frais de port|"
        r"livraison gratuite|livrez[- ]vous)\b",
    ),
    (
        "returns_faq",
        r"\b(?:politique de retour|comment retourner|renvoyer un article|"
        r"delai de retour|delai de retractation)\b",
    ),
    (
        "payment_faq",
        r"\b(?:moyens? de paiement|modes? de paiement|payer par|payer en 4x|"
        r"paypal|apple pay|google pay|visa|sepa)\b",
    ),
    (
        "hours_faq",
        r"\b(?:horaires?|ouvert|joignable|heures d'ouverture|service client)\b",
    ),
    (
        "warranty_faq",
        r"\b(?:garantie|duree de garantie|combien de mois est garanti)\b",
    ),
    (
        "price_stock_faq",
        r"\b(?:quel est le prix|combien coute|en stock|disponible|rupture|"
        r"poids du|references?)\b",
    ),
    (
        "tracking_faq",
        r"\b(?:ou est ma commande|ou en est mon colis|statut de ma commande|"
        r"statut de mon colis|suivi de colis)\b",
    ),
)

POLICY_CATEGORY_RE = re.compile(
    r"\b(?:livraison|livrez|frais de port|retour|retourner|renvoyer|"
    r"retractation|remboursement|paiement|payer|paypal|apple pay|google pay|"
    r"visa|sepa|horaires?|support|service client|douane|dedouanement)\b"
)


class ClassifierVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tier: LLMTargetTier
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=3, max_length=240)


class HeuristicAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tier: LLMTargetTier | None = None
    complex_score: int = Field(ge=0)
    simple_score: int = Field(ge=0)
    confidence: float = Field(ge=0.0, le=1.0)
    signals: tuple[str, ...] = ()
    bypass_cache: bool = False
    cache_category: CacheCategory = "general"


class RoutingOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: RouteDecision
    cache_category: CacheCategory = "general"
    router_overhead_ms: float = Field(ge=0.0)
    n1_invoked: bool = False
    n1_requested_model: str | None = None
    n1_actual_model: str | None = None
    n1_prompt_tokens: int = Field(default=0, ge=0)
    n1_completion_tokens: int = Field(default=0, ge=0)
    n1_reasoning_tokens: int = Field(default=0, ge=0)
    n1_tokens_estimated: bool = False
    n1_latency_ms: float = Field(default=0.0, ge=0.0)
    n1_error: str | None = None


def infer_cache_category(
    norm_text: str,
    entities: EntityFingerprint,
) -> CacheCategory:
    """Classe la requête pour appliquer le TTL adapté (24 h policy / 1 h catalog)."""
    if entities.skus or entities.products or entities.brands:
        return "catalog"
    if POLICY_CATEGORY_RE.search(norm_text):
        return "policy"
    return "general"


def assess_complexity_n0(
    query: str,
    *,
    known_brands: set[str] | frozenset[str] = DEFAULT_BRANDS,
    simple_max_chars: int = 120,
    complex_min_chars: int = 300,
) -> HeuristicAssessment:
    """Évaluation déterministe Niveau 0 (Python pur, typiquement < 1 ms)."""
    stripped = query.strip()
    norm = normalize_text(stripped)
    entities = extract_entities(stripped, known_brands=known_brands)
    cache_category = infer_cache_category(norm, entities)
    q_marks = stripped.count("?")
    length = len(stripped)

    complex_score = 0
    simple_score = 0
    signals: list[str] = []

    if len(entities.products) >= 2:
        complex_score += 2
        signals.append(f"multi_products:{len(entities.products)}")
    if len(entities.skus) >= 2:
        complex_score += 2
        signals.append(f"multi_skus:{len(entities.skus)}")
    if len(entities.brands) >= 2:
        complex_score += 2
        signals.append(f"multi_brands:{len(entities.brands)}")
    if q_marks > 2:
        complex_score += 2
        signals.append(f"many_questions:{q_marks}")
    elif q_marks == 2:
        complex_score += 1
        signals.append("two_questions")
    if length > complex_min_chars:
        complex_score += 2
        signals.append(f"long_prompt:{length}")
    elif length > 160:
        complex_score += 1
        signals.append(f"medium_prompt:{length}")

    for label, pattern in STRONG_COMPLEX_PATTERNS:
        if re.search(pattern, norm):
            complex_score += 2
            signals.append(f"strong:{label}")

    for label, pattern in MODERATE_COMPLEX_PATTERNS:
        if re.search(pattern, norm):
            complex_score += 1
            signals.append(f"mod:{label}")

    for label, pattern in SIMPLE_FAQ_PATTERNS:
        if re.search(pattern, norm):
            simple_score += 2
            signals.append(f"faq:{label}")

    if complex_score >= 2:
        confidence = min(0.98, 0.84 + 0.03 * complex_score)
        return HeuristicAssessment(
            tier="complex",
            complex_score=complex_score,
            simple_score=simple_score,
            confidence=round(confidence, 2),
            signals=tuple(signals),
            bypass_cache=entities.is_personal_order,
            cache_category=cache_category,
        )

    if simple_score >= 2 and complex_score == 0 and length <= simple_max_chars and q_marks <= 1:
        return HeuristicAssessment(
            tier="simple",
            complex_score=complex_score,
            simple_score=simple_score,
            confidence=0.92,
            signals=tuple(signals),
            bypass_cache=entities.is_personal_order,
            cache_category=cache_category,
        )

    return HeuristicAssessment(
        tier=None,
        complex_score=complex_score,
        simple_score=simple_score,
        confidence=0.50,
        signals=tuple(signals) or ("ambiguous_no_signal",),
        bypass_cache=entities.is_personal_order,
        cache_category=cache_category,
    )


class HybridComplexityRouter:
    """Routeur hybride Niveau 0 (heuristiques) + Niveau 1 (LLM JSON strict)."""

    def __init__(
        self,
        *,
        classifier_provider: BaseLLMProvider | None = None,
        classifier_model_id: str | None = None,
        classifier_fallbacks: list[str] | None = None,
        classifier_timeout_seconds: float = 2.0,
        classifier_max_tokens: int = 256,
        min_confidence: float = 0.70,
        known_brands: set[str] | frozenset[str] = DEFAULT_BRANDS,
    ) -> None:
        if not 0.0 < min_confidence <= 1.0:
            raise ValueError("min_confidence doit être dans ]0, 1].")
        if classifier_timeout_seconds <= 0.0:
            raise ValueError("classifier_timeout_seconds doit être > 0.")
        self._classifier = classifier_provider
        self._model_id = classifier_model_id
        self._fallbacks = classifier_fallbacks
        self._timeout = classifier_timeout_seconds
        self._max_tokens = classifier_max_tokens
        self._min_confidence = min_confidence
        self._known_brands = known_brands

    def _fallback_outcome(
        self,
        *,
        started: float,
        reason: str,
        bypass_cache: bool,
        cache_category: CacheCategory,
        n1_invoked: bool = False,
        n1_requested_model: str | None = None,
        n1_actual_model: str | None = None,
        n1_prompt_tokens: int = 0,
        n1_completion_tokens: int = 0,
        n1_reasoning_tokens: int = 0,
        n1_tokens_estimated: bool = False,
        n1_latency_ms: float = 0.0,
        n1_error: str | None = None,
    ) -> RoutingOutcome:
        overhead_ms = round((time.perf_counter() - started) * 1000, 2)
        return RoutingOutcome(
            decision=RouteDecision(
                tier="complex",
                reason=reason[:240],
                classifier_source="fallback",
                confidence=0.0,
                bypass_cache=bypass_cache,
            ),
            cache_category=cache_category,
            router_overhead_ms=overhead_ms,
            n1_invoked=n1_invoked,
            n1_requested_model=n1_requested_model,
            n1_actual_model=n1_actual_model,
            n1_prompt_tokens=n1_prompt_tokens,
            n1_completion_tokens=n1_completion_tokens,
            n1_reasoning_tokens=n1_reasoning_tokens,
            n1_tokens_estimated=n1_tokens_estimated,
            n1_latency_ms=n1_latency_ms,
            n1_error=n1_error,
        )

    async def route(
        self,
        query: str,
        *,
        force_tier: TierName | None = None,
    ) -> RoutingOutcome:
        started = time.perf_counter()
        assessment = assess_complexity_n0(
            query,
            known_brands=self._known_brands,
        )

        # 1. Forçage explicite (tests, debug ou override client API).
        if force_tier is not None:
            overhead_ms = round((time.perf_counter() - started) * 1000, 2)
            return RoutingOutcome(
                decision=RouteDecision(
                    tier=force_tier,
                    reason=f"Tier forcé explicitement vers '{force_tier}'.",
                    classifier_source="forced",
                    confidence=1.0,
                    bypass_cache=assessment.bypass_cache,
                ),
                cache_category=assessment.cache_category,
                router_overhead_ms=overhead_ms,
            )

        # 2. Décision déterministe Niveau 0 (< 2 ms).
        if assessment.tier is not None:
            overhead_ms = round((time.perf_counter() - started) * 1000, 2)
            joined = ", ".join(assessment.signals[:4])
            return RoutingOutcome(
                decision=RouteDecision(
                    tier=assessment.tier,
                    reason=f"Niveau 0 ({joined})"[:240],
                    classifier_source="heuristic_n0",
                    confidence=assessment.confidence,
                    bypass_cache=assessment.bypass_cache,
                ),
                cache_category=assessment.cache_category,
                router_overhead_ms=overhead_ms,
            )

        # 3. Zone grise : absence de classifieur N1 -> fail-safe 'complex'.
        if self._classifier is None or not self._model_id:
            return self._fallback_outcome(
                started=started,
                reason="Zone grise sans classifieur N1 : escalade de sécurité.",
                bypass_cache=assessment.bypass_cache,
                cache_category=assessment.cache_category,
                n1_error="classifier_unconfigured",
            )

        # 4. Niveau 1 : appel rapide avec JSON Schema strict et timeout court.
        try:
            llm_result = await asyncio.wait_for(
                self._classifier.generate(
                    messages=[
                        ChatMessage(
                            role="system",
                            content=CLASSIFIER_SYSTEM_PROMPT,
                        ),
                        ChatMessage(role="user", content=query.strip()),
                    ],
                    model_id=self._model_id,
                    temperature=0.0,
                    max_tokens=self._max_tokens,
                    response_schema=ClassifierVerdict,
                    fallback_models=self._fallbacks,
                ),
                timeout=self._timeout,
            )
        except TimeoutError:
            return self._fallback_outcome(
                started=started,
                reason=(
                    f"Timeout classifieur N1 (> {self._timeout:.1f} s) : escalade vers complex."
                ),
                bypass_cache=assessment.bypass_cache,
                cache_category=assessment.cache_category,
                n1_invoked=True,
                n1_requested_model=self._model_id,
                n1_error="timeout",
            )
        except LLMProviderError as exc:
            return self._fallback_outcome(
                started=started,
                reason=f"Erreur classifieur N1 ({exc.status_code}) : escalade.",
                bypass_cache=assessment.bypass_cache,
                cache_category=assessment.cache_category,
                n1_invoked=True,
                n1_requested_model=self._model_id,
                n1_error=exc.error_origin or f"http_{exc.status_code}",
            )

        try:
            verdict = ClassifierVerdict.model_validate_json(llm_result.content)
        except ValidationError:
            return self._fallback_outcome(
                started=started,
                reason="JSON classifieur N1 invalide : escalade vers complex.",
                bypass_cache=assessment.bypass_cache,
                cache_category=assessment.cache_category,
                n1_invoked=True,
                n1_requested_model=llm_result.requested_model,
                n1_actual_model=llm_result.actual_model,
                n1_prompt_tokens=llm_result.prompt_tokens,
                n1_completion_tokens=llm_result.completion_tokens,
                n1_reasoning_tokens=llm_result.reasoning_tokens,
                n1_tokens_estimated=llm_result.tokens_estimated,
                n1_latency_ms=llm_result.latency_ms,
                n1_error="invalid_json",
            )

        if verdict.confidence < self._min_confidence:
            return self._fallback_outcome(
                started=started,
                reason=(
                    f"Confiance N1 insuffisante ({verdict.confidence:.2f} < "
                    f"{self._min_confidence:.2f}) : escalade vers complex."
                ),
                bypass_cache=assessment.bypass_cache,
                cache_category=assessment.cache_category,
                n1_invoked=True,
                n1_requested_model=llm_result.requested_model,
                n1_actual_model=llm_result.actual_model,
                n1_prompt_tokens=llm_result.prompt_tokens,
                n1_completion_tokens=llm_result.completion_tokens,
                n1_reasoning_tokens=llm_result.reasoning_tokens,
                n1_tokens_estimated=llm_result.tokens_estimated,
                n1_latency_ms=llm_result.latency_ms,
                n1_error="low_confidence",
            )

        overhead_ms = round((time.perf_counter() - started) * 1000, 2)
        return RoutingOutcome(
            decision=RouteDecision(
                tier=verdict.tier,
                reason=f"Niveau 1 : {verdict.reason}"[:240],
                classifier_source="llm_n1",
                confidence=verdict.confidence,
                bypass_cache=assessment.bypass_cache,
            ),
            cache_category=assessment.cache_category,
            router_overhead_ms=overhead_ms,
            n1_invoked=True,
            n1_requested_model=llm_result.requested_model,
            n1_actual_model=llm_result.actual_model,
            n1_prompt_tokens=llm_result.prompt_tokens,
            n1_completion_tokens=llm_result.completion_tokens,
            n1_reasoning_tokens=llm_result.reasoning_tokens,
            n1_tokens_estimated=llm_result.tokens_estimated,
            n1_latency_ms=llm_result.latency_ms,
        )
