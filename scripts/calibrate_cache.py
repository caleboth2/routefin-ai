"""Calibre le seuil cosinus du cache sémantique sur 20 paires FR.

10 reformulations légitimes (doivent déclencher HIT)
10 pièges sémantiques proches (doivent déclencher MISS)

Prérequis : Redis 8 démarré (`docker compose up -d redis`).

Usage:
    uv run python scripts/calibrate_cache.py
    uv run python scripts/calibrate_cache.py --redis-url redis://localhost:6379/0
"""

import argparse
import asyncio
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.cache.semantic_cache import EcommerceSemanticCache  # noqa: E402
from app.core.config import get_settings  # noqa: E402

TENANT = "calib_tenant"
THRESHOLDS = (0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.22, 0.25, 0.28, 0.30, 0.35)
POSITIVE_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "Quels sont les délais de livraison en France ?",
        "Combien de temps prend une livraison en France ?",
    ),
    (
        "Comment retourner un article ?",
        "Quelle est la procédure pour renvoyer un produit ?",
    ),
    (
        "Acceptez-vous le paiement par PayPal ?",
        "Puis-je régler ma commande avec PayPal ?",
    ),
    (
        "Quels sont les horaires du support client ?",
        "À quelles heures le service client est-il joignable ?",
    ),
    (
        "Quelle est la garantie de l'iPhone 15 ?",
        "Combien de temps dure la garantie sur un iPhone 15 ?",
    ),
    (
        "Quel est le prix du Sony WH-1000XM5 ?",
        "Combien coûte le casque Sony WH-1000XM5 ?",
    ),
    (
        "Le Google Pixel 8a est-il en stock ?",
        "Avez-vous encore du stock pour le Google Pixel 8a ?",
    ),
    (
        "Proposez-vous la livraison gratuite en France dès 75 EUR ?",
        "Les frais de port en France sont-ils offerts à partir de 75 € ?",
    ),
    (
        "Quels moyens de paiement sont disponibles ?",
        "Comment puis-je payer sur votre boutique ?",
    ),
    (
        "Quelle est la garantie de la machine De'Longhi Dedica Arte ?",
        "Combien de mois est garantie la De'Longhi EC885 ?",
    ),
)

NEGATIVE_TRAPS: tuple[tuple[str, str], ...] = (
    ("Quelle est la garantie de l'iPhone 15 ?", "Quelle est la garantie du Galaxy S24 ?"),
    ("Délai de livraison à Paris ?", "Délai de livraison à Douala ?"),
    ("Délai de livraison en France ?", "Délai de livraison en Belgique ?"),
    ("Prix du produit PHN-101 ?", "Prix du produit PHN-102 ?"),
    ("L'iPhone 15 128 Go est-il disponible ?", "L'iPhone 15 256 Go est-il disponible ?"),
    ("Paiement en 4x dès 100 EUR ?", "Paiement en 4x dès 500 EUR ?"),
    ("Où est ma commande CMD-12345 ?", "Où est ma commande CMD-99999 ?"),
    ("Retour produit sous 30 jours ?", "Retour produit sous 14 jours ?"),
    ("Garantie du MacBook Air M2 ?", "Garantie du ThinkPad E14 ?"),
    ("Livraison express à Lyon ?", "Livraison express à Genève ?"),
)


async def run_calibration(redis_url: str) -> int:
    settings = get_settings()
    cache = EcommerceSemanticCache.from_redis(
        redis_url=redis_url,
        cache_name="routefin_calib_tmp",
        distance_threshold=0.20,
        fastembed_cache_path=settings.fastembed_cache_path,
        catalog_path=settings.catalog_path,
        overwrite=True,
    )

    try:
        # Warm-up (charge le modèle ONNX en mémoire une fois avant chronométrage).
        await cache.store(
            prompt="warm-up",
            response="ok",
            tenant_id="warmup",
            category="policy",
        )
        await cache.clear()

        print(
            f"{'Seuil':<7} | {'Hit Vrais':<10} | {'FP Sans Garde':<14} "
            f"| {'FP Avec Garde':<14} | {'Lat. méd. ms':<12}"
        )
        print("-" * 70)

        for threshold in THRESHOLDS:
            tp = 0
            fp_raw = 0
            fp_guarded = 0
            latencies: list[float] = []

            for seed, query in POSITIVE_PAIRS:
                await cache.clear()
                await cache.store(
                    prompt=seed,
                    response="Réponse de référence",
                    tenant_id=TENANT,
                    category="policy",
                    tokens_in=120,
                    tokens_out=60,
                    original_model="calib",
                )
                res = await cache.lookup(
                    prompt=query,
                    tenant_id=TENANT,
                    distance_threshold=threshold,
                    enforce_entity_guard=True,
                )
                latencies.append(res.lookup_latency_ms)
                if res.hit:
                    tp += 1

            for seed, trap in NEGATIVE_TRAPS:
                await cache.clear()
                await cache.store(
                    prompt=seed,
                    response="Réponse de référence",
                    tenant_id=TENANT,
                    category="policy",
                    tokens_in=120,
                    tokens_out=60,
                    original_model="calib",
                )
                raw = await cache.lookup(
                    prompt=trap,
                    tenant_id=TENANT,
                    distance_threshold=threshold,
                    enforce_entity_guard=False,
                )
                guarded = await cache.lookup(
                    prompt=trap,
                    tenant_id=TENANT,
                    distance_threshold=threshold,
                    enforce_entity_guard=True,
                )
                if raw.hit:
                    fp_raw += 1
                if guarded.hit:
                    fp_guarded += 1

            med_ms = round(statistics.median(latencies), 2)
            print(
                f"{threshold:<7.2f} | {tp:>2}/10 ({tp * 10:>2}%) "
                f"| {fp_raw:>2}/10 ({fp_raw * 10:>3}%)   "
                f"| {fp_guarded:>2}/10 ({fp_guarded * 10:>3}%)   "
                f"| {med_ms:<12.2f}"
            )
    finally:
        await cache.drop()
        await cache.aclose()

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibre le seuil cosinus Redis 8.")
    parser.add_argument(
        "--redis-url",
        default="redis://localhost:6379/0",
        help="URL Redis accessible depuis l'hôte (défaut: redis://localhost:6379/0).",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run_calibration(args.redis_url)))
