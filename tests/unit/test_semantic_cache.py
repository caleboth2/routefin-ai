import pytest

from app.cache.entities import extract_entities
from app.cache.semantic_cache import EcommerceSemanticCache


class FakeSemanticCacheBackend:
    """Simule RedisVL SemanticCache en mémoire pour tester la CI sans Redis."""

    def __init__(self, candidates: list[dict] | None = None) -> None:
        self.candidates = candidates or []
        self.stored: list[dict] = []
        self.last_check_kwargs: dict = {}

    async def acheck(self, **kwargs) -> list[dict]:
        self.last_check_kwargs = kwargs
        return list(self.candidates)

    async def astore(self, **kwargs) -> str:
        self.stored.append(kwargs)
        return f"fake:{len(self.stored)}"

    async def aclear(self) -> None:
        self.candidates.clear()
        self.stored.clear()

    async def adrop(self) -> None:
        await self.aclear()

    async def adisconnect(self) -> None:
        return None


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (
            "Quels sont les délais de livraison en France ?",
            "Combien de temps prend la livraison en France ?",
        ),
        (
            "Quelle est la garantie de l'iPhone 15 ?",
            "Combien de temps dure la garantie de l'iPhone 15 ?",
        ),
        (
            "Puis-je payer en 4x à partir de 100 € ?",
            "Acceptez-vous le paiement en 4x dès 100 EUR ?",
        ),
        (
            "Garantie De'Longhi Dedica Arte ?",
            "Garantie Delonghi EC885 ?",
        ),
    ],
)
def test_entity_fingerprint_allows_true_paraphrases(a: str, b: str) -> None:
    assert extract_entities(a).conflicts_with(extract_entities(b)) is None


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Garantie de l'iPhone 15 ?", "Garantie du Galaxy S24 ?"),
        ("Livraison à Paris ?", "Livraison à Douala ?"),
        ("Livraison en France ?", "Livraison en Belgique ?"),
        ("Prix du PHN-101 ?", "Prix du PHN-102 ?"),
        ("iPhone 15 128 Go disponible ?", "iPhone 15 256 Go disponible ?"),
        ("Paiement en 4x dès 100 EUR ?", "Paiement en 4x dès 500 EUR ?"),
        ("Où est ma commande CMD-12345 ?", "Où est ma commande CMD-99999 ?"),
        ("Retour sous 30 jours ?", "Retour sous 14 jours ?"),
        ("Livraison vers le Cameroun ?", "Livraison en général ?"),
        ("Délai livraison express à Genève ?", "Délai livraison express à Lyon ?"),
    ],
)
def test_entity_fingerprint_blocks_semantic_traps(a: str, b: str) -> None:
    assert extract_entities(a).conflicts_with(extract_entities(b)) is not None


def test_order_ref_vs_sku_disambiguation() -> None:
    cmd = extract_entities("Statut de la commande CMD-12345 ?")
    assert cmd.is_personal_order is True
    assert cmd.order_refs == frozenset({"CMD-12345"})
    assert not cmd.skus

    buy_sku = extract_entities("J'ai commandé PHN-101, délai ?")
    assert buy_sku.is_personal_order is False
    assert buy_sku.skus == frozenset({"PHN-101"})
    assert not buy_sku.order_refs

    assert "ue" not in extract_entities("Quelle rue pour le retour ?").locations
    assert "lg" not in extract_entities("Quel est l'avantage ?").brands


async def test_cache_bypasses_personal_order_for_read_and_write() -> None:
    backend = FakeSemanticCacheBackend(
        candidates=[
            {
                "prompt": "Où est ma commande CMD-99999 ?",
                "response": "Colis livré hier.",
                "vector_distance": 0.02,
                "metadata": {"tokens_in": 100, "tokens_out": 40},
            }
        ]
    )
    cache = EcommerceSemanticCache(backend=backend)

    res = await cache.lookup(
        prompt="Où est ma commande CMD-12345 ?",
        tenant_id="shop_fr_demo",
    )
    assert res.hit is False
    assert res.bypassed is True
    assert res.rejected_reason == "personal_order"
    assert backend.last_check_kwargs == {}

    stored_key = await cache.store(
        prompt="Où est ma commande CMD-12345 ?",
        response="En transit.",
        tenant_id="shop_fr_demo",
    )
    assert stored_key is None
    assert backend.stored == []


async def test_cache_skips_conflicting_candidate_and_hits_valid_second() -> None:
    backend = FakeSemanticCacheBackend(
        candidates=[
            {
                "prompt": "Quelle est la garantie de l'iPhone 15 ?",
                "response": "24 mois Apple.",
                "vector_distance": 0.03,
                "metadata": {"tokens_in": 110, "tokens_out": 30},
            },
            {
                "prompt": "Garantie du Galaxy S24 ?",
                "response": "24 mois Samsung.",
                "vector_distance": 0.06,
                "metadata": {
                    "tokens_in": 120,
                    "tokens_out": 35,
                    "original_model": "liquid/lfm-3-1.7b:free",
                },
            },
        ]
    )
    cache = EcommerceSemanticCache(backend=backend)

    res = await cache.lookup(
        prompt="Combien de temps est garanti le Galaxy S24 ?",
        tenant_id="shop_fr_demo",
        category="catalog",
    )
    assert res.hit is True
    assert res.response == "24 mois Samsung."
    assert res.distance == 0.06
    assert res.avoided_tokens_in == 120
    assert res.avoided_tokens_out == 35
    assert res.original_model == "liquid/lfm-3-1.7b:free"


async def test_cache_rejects_entity_mismatch_and_uses_policy_ttl() -> None:
    backend = FakeSemanticCacheBackend(
        candidates=[
            {
                "prompt": "Livraison à Paris ?",
                "response": "2 à 4 jours ouvrés.",
                "vector_distance": 0.04,
                "metadata": {"tokens_in": 80, "tokens_out": 20},
            }
        ]
    )
    cache = EcommerceSemanticCache(
        backend=backend,
        default_ttl_seconds=3600,
        policy_ttl_seconds=86_400,
    )

    miss = await cache.lookup(
        prompt="Livraison à Douala ?",
        tenant_id="shop_fr_demo",
    )
    assert miss.hit is False
    assert miss.rejected_reason == "locations"
    assert miss.distance == 0.04

    await cache.store(
        prompt="Délais de livraison en France ?",
        response="2 à 4 jours ouvrés.",
        tenant_id="shop_fr_demo",
        category="policy",
        tokens_in=90,
        tokens_out=25,
        original_model="mock",
    )
    assert backend.stored[0]["ttl"] == 86_400
    assert backend.stored[0]["filters"] == {
        "tenant_id": "shop_fr_demo",
        "category": "policy",
    }
