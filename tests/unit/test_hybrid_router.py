import asyncio
import statistics

import pytest

from app.providers.base import ChatMessage, LLMProviderError, LLMResult
from app.providers.mock import MockProvider
from app.router.hybrid_router import (
    HybridComplexityRouter,
    assess_complexity_n0,
)

ANNOTATED_30: tuple[tuple[str, str, bool], ...] = (
    # --- 15 requêtes simples (FAQ / suivi) ---
    ("Quels sont les délais de livraison en France ?", "simple", False),
    ("Comment retourner un article ?", "simple", False),
    ("Acceptez-vous le paiement par PayPal ?", "simple", False),
    ("Quels sont les horaires du support client ?", "simple", False),
    ("Quelle est la garantie de l'iPhone 15 ?", "simple", False),
    ("Quel est le prix du Sony WH-1000XM5 ?", "simple", False),
    ("Le Google Pixel 8a est-il en stock ?", "simple", False),
    ("Proposez-vous la livraison gratuite dès 75 EUR en France ?", "simple", False),
    ("Quels moyens de paiement sont disponibles ?", "simple", False),
    ("Où est ma commande CMD-12345 ?", "simple", True),
    ("Quel est le statut de mon colis ?", "simple", True),
    ("Combien coûte le JBL Tune 770NC ?", "simple", False),
    ("Le Xiaomi Redmi Note 13 Pro est-il disponible ?", "simple", False),
    ("Quelle est la durée de garantie du ThinkPad E14 ?", "simple", False),
    ("Livrez-vous au Cameroun ?", "simple", False),
    # --- 12 requêtes complexes (comparatif, calcul, litige, multi-critères) ---
    (
        "Compare l'iPhone 15 128 Go et le Galaxy S24 256 Go pour 800 EUR max.",
        "complex",
        False,
    ),
    (
        "Quel ordinateur portable me recommandes-tu pour du télétravail avec "
        "un budget de 900 EUR et une bonne autonomie ?",
        "complex",
        False,
    ),
    (
        "Ma commande CMD-45892 est arrivée avec un accessoire manquant et "
        "j'avais payé la livraison express : calcule le remboursement partiel "
        "avec la décote de 15 %.",
        "complex",
        True,
    ),
    (
        "Rédige une réponse argumentée à un litige client concernant un "
        "casque Sony WH-1000XM5 reçu endommagé.",
        "complex",
        False,
    ),
    (
        "ThinkPad E14 vs MacBook Air M2 vs ASUS Vivobook 15 : tableau "
        "comparatif selon poids, garantie et RAM.",
        "complex",
        False,
    ),
    (
        "J'hésite entre le PHN-101 et le PHN-103. Lequel choisir pour la photo ?",
        "complex",
        False,
    ),
    (
        "Calculer le montant net à rembourser si je retourne un article de "
        "219 EUR en France avec frais de retour déduits.",
        "complex",
        False,
    ),
    (
        "Pouvez-vous vérifier la garantie du Dell U2723QE ? Et le délai vers "
        "Douala ? Et si PayPal 4x s'applique ?",
        "complex",
        False,
    ),
    (
        "Peut-on utiliser l'Anker 735 GaNPrime 65 W pour alimenter un "
        "MacBook Air M2 en voyage ? En tenant compte des ports disponibles.",
        "complex",
        False,
    ),
    (
        "Je souhaite équiper 3 employés en télétravail avec un budget total "
        "de 2 500 EUR incluant écran, laptop et hub USB-C ; proposez une "
        "configuration optimale respectant ces contraintes.",
        "complex",
        False,
    ),
    (
        "Quelle différence entre la livraison standard en Belgique et express "
        "en Suisse, sachant que le panier fait 160 EUR ?",
        "complex",
        False,
    ),
    (
        "Est-ce que le hub Ugreen Revodok 1071 est compatible avec le MacBook Air ?",
        "complex",
        False,
    ),
    # --- 3 requêtes zone grise (doivent déclencher Niveau 1) ---
    (
        "Que pensez-vous de la De'Longhi Dedica Arte EC885 pour une petite cuisine ?",
        "simple",
        False,
    ),
    (
        "Puis-je fractionner un panier de 99 EUR ou faut-il ajouter un accessoire ?",
        "simple",
        False,
    ),
    (
        "Si je renvoie un produit déjà ouvert après 20 jours, est-ce accepté ?",
        "simple",
        False,
    ),
)


class SlowProvider:
    provider_name = "slow"

    async def generate(self, **kwargs) -> LLMResult:
        await asyncio.sleep(0.25)
        raise AssertionError("Ne devrait pas atteindre la fin avant timeout.")

    async def aclose(self) -> None:
        return None


class RawContentProvider:
    provider_name = "raw"

    def __init__(self, content: str) -> None:
        self._content = content

    async def generate(
        self,
        *,
        messages: list[ChatMessage],
        model_id: str,
        **kwargs,
    ) -> LLMResult:
        return LLMResult(
            content=self._content,
            provider=self.provider_name,
            requested_model=model_id,
            actual_model=model_id,
            prompt_tokens=45,
            completion_tokens=12,
            reasoning_tokens=4,
            latency_ms=85.0,
        )

    async def aclose(self) -> None:
        return None


class FailingProvider:
    provider_name = "failing"

    async def generate(self, **kwargs) -> LLMResult:
        raise LLMProviderError(
            "429 upstream",
            provider="openrouter",
            status_code=429,
            error_origin="upstream_provider_shared_pool",
            retryable=True,
        )

    async def aclose(self) -> None:
        return None


async def test_30_query_benchmark_hits_accuracy_and_overhead_targets() -> None:
    classifier = MockProvider(
        canned_json={
            "tier": "simple",
            "confidence": 0.88,
            "reason": "Question unique sans calcul ni comparatif.",
        },
        latency_ms=12.0,
    )
    router = HybridComplexityRouter(
        classifier_provider=classifier,
        classifier_model_id="liquid/lfm-3-1.7b:free",
        classifier_timeout_seconds=2.0,
    )

    correct = 0
    overheads: list[float] = []
    n1_calls = 0

    for query, expected_tier, expected_bypass in ANNOTATED_30:
        outcome = await router.route(query)
        overheads.append(outcome.router_overhead_ms)
        if outcome.n1_invoked:
            n1_calls += 1
        assert outcome.decision.bypass_cache is expected_bypass, query
        if outcome.decision.tier == expected_tier:
            correct += 1

    accuracy = correct / len(ANNOTATED_30)
    median_overhead = statistics.median(overheads)

    assert len(ANNOTATED_30) == 30
    assert n1_calls == 3
    assert accuracy >= 0.90, f"Précision insuffisante : {accuracy:.2%}"
    assert median_overhead < 30.0, f"Overhead trop élevé : {median_overhead} ms"


async def test_force_tier_preserves_personal_order_cache_bypass() -> None:
    router = HybridComplexityRouter()
    outcome = await router.route(
        "Où est ma commande CMD-12345 ?",
        force_tier="complex",
    )
    assert outcome.decision.tier == "complex"
    assert outcome.decision.classifier_source == "forced"
    assert outcome.decision.bypass_cache is True
    assert outcome.n1_invoked is False


async def test_n1_timeout_escalates_to_complex() -> None:
    router = HybridComplexityRouter(
        classifier_provider=SlowProvider(),
        classifier_model_id="liquid/lfm-3-1.7b:free",
        classifier_timeout_seconds=0.05,
    )
    outcome = await router.route("Que pensez-vous de la De'Longhi EC885 ?")
    assert outcome.decision.tier == "complex"
    assert outcome.decision.classifier_source == "fallback"
    assert outcome.n1_invoked is True
    assert outcome.n1_error == "timeout"


async def test_n1_invalid_json_escalates_and_tracks_tokens() -> None:
    router = HybridComplexityRouter(
        classifier_provider=RawContentProvider("not-valid-json"),
        classifier_model_id="liquid/lfm-3-1.7b:free",
    )
    outcome = await router.route("Que pensez-vous de la De'Longhi EC885 ?")
    assert outcome.decision.tier == "complex"
    assert outcome.decision.classifier_source == "fallback"
    assert outcome.n1_error == "invalid_json"
    assert outcome.n1_prompt_tokens == 45
    assert outcome.n1_completion_tokens == 12
    assert outcome.n1_reasoning_tokens == 4


async def test_n1_low_confidence_escalates_to_complex() -> None:
    classifier = MockProvider(
        canned_json={
            "tier": "simple",
            "confidence": 0.55,
            "reason": "Ambiguïté entre question simple et conseil.",
        }
    )
    router = HybridComplexityRouter(
        classifier_provider=classifier,
        classifier_model_id="liquid/lfm-3-1.7b:free",
        min_confidence=0.70,
    )
    outcome = await router.route("Que pensez-vous de la De'Longhi EC885 ?")
    assert outcome.decision.tier == "complex"
    assert outcome.decision.classifier_source == "fallback"
    assert outcome.n1_error == "low_confidence"


async def test_n1_provider_error_escalates_gracefully() -> None:
    router = HybridComplexityRouter(
        classifier_provider=FailingProvider(),
        classifier_model_id="liquid/lfm-3-1.7b:free",
    )
    outcome = await router.route("Que pensez-vous de la De'Longhi EC885 ?")
    assert outcome.decision.tier == "complex"
    assert outcome.decision.classifier_source == "fallback"
    assert outcome.n1_error == "upstream_provider_shared_pool"


@pytest.mark.parametrize(
    ("query", "expected_cat"),
    [
        ("Quels sont les délais de livraison en France ?", "policy"),
        ("Quelle est la garantie du PHN-101 ?", "catalog"),
        ("Que proposez-vous aujourd'hui ?", "general"),
    ],
)
def test_cache_category_inference(query: str, expected_cat: str) -> None:
    assessment = assess_complexity_n0(query)
    assert assessment.cache_category == expected_cat
