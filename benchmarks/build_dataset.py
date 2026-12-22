"""Génère les datasets stratifiés e-commerce FR pour le benchmark [CARD-12].

Sorties déterministes :
    - benchmarks/dataset_ecommerce_fr.jsonl  (100 requêtes : 50/25/15/10)
    - benchmarks/golden_live_45.jsonl        (45 requêtes : 22/11/7/5)

Usage:
    uv run python benchmarks/build_dataset.py
"""

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
FULL_PATH = OUT_DIR / "dataset_ecommerce_fr.jsonl"
LIVE_PATH = OUT_DIR / "golden_live_45.jsonl"

# ---------------------------------------------------------------------------
# 1. 50 requêtes SIMPLES (FAQ livraison, retours, garanties, paiement, stock)
# ---------------------------------------------------------------------------
SIMPLE_ROWS: list[dict] = [
    # --- 12 graines de base (paraphrases & pièges live) ---
    {
        "id": "S01",
        "query": "Quels sont les délais de livraison en France métropolitaine ?",
        "expected_facts": ["2 à 4 jours ouvrés", "6,90", "75"],
        "live": True,
    },
    {
        "id": "S02",
        "query": "Comment retourner un article acheté sur la boutique ?",
        "expected_facts": ["30 jours"],
        "live": True,
    },
    {
        "id": "S03",
        "query": "Acceptez-vous le paiement par PayPal ?",
        "expected_facts": ["PayPal", "4x", "100"],
        "live": True,
    },
    {
        "id": "S04",
        "query": "Quels sont les horaires du service client ?",
        "expected_facts": ["09:00", "18:00", "samedi", "10:00", "14:00"],
        "live": True,
    },
    {
        "id": "S05",
        "query": "Quelle est la garantie de l'iPhone 15 ?",
        "expected_facts": ["24 mois"],
        "live": True,
    },
    {
        "id": "S06",
        "query": "Quel est le prix du Sony WH-1000XM5 ?",
        "expected_facts": ["329"],
        "live": True,
    },
    {
        "id": "S07",
        "query": "Le Google Pixel 8a est-il en stock ?",
        "expected_facts": ["22"],
        "live": True,
    },
    {
        "id": "S08",
        "query": "Quel est le prix du PHN-101 ?",
        "expected_facts": ["769", "iPhone 15"],
        "live": True,
    },
    {
        "id": "S09",
        "query": "Quels sont les délais de livraison à Paris ?",
        "expected_facts": ["2 à 4 jours ouvrés"],
        "live": True,
    },
    {
        "id": "S10",
        "query": "Le paiement en 4x est-il disponible dès 100 EUR ?",
        "expected_facts": ["PayPal", "100"],
        "live": True,
    },
    {
        "id": "S11",
        "query": "Où est ma commande CMD-12345 ?",
        "expected_facts": ["suivi"],
        "live": True,
    },
    {
        "id": "S12",
        "query": "L'iPhone 15 128 Go est-il disponible ?",
        "expected_facts": ["14", "769"],
        "live": True,
    },
    # --- 10 autres requêtes simples incluses dans golden_live_45 (total 22) ---
    {
        "id": "S13",
        "query": "Quels moyens de paiement sont disponibles ?",
        "expected_facts": ["Visa", "PayPal", "Apple Pay", "SEPA"],
        "live": True,
    },
    {
        "id": "S14",
        "query": "Quelle est la garantie de la De'Longhi Dedica Arte EC885 ?",
        "expected_facts": ["24 mois"],
        "live": True,
    },
    {
        "id": "S15",
        "query": "Le Xiaomi Redmi Note 13 Pro est-il en stock ?",
        "expected_facts": ["0", "rupture"],
        "live": True,
    },
    {
        "id": "S16",
        "query": "Proposez-vous la livraison gratuite en France dès 75 EUR ?",
        "expected_facts": ["75"],
        "live": True,
    },
    {
        "id": "S17",
        "query": "Livrez-vous au Cameroun ?",
        "expected_facts": ["7 à 12 jours ouvrés", "39"],
        "live": True,
    },
    {
        "id": "S18",
        "query": "Combien coûte le JBL Tune 770NC ?",
        "expected_facts": ["99"],
        "live": True,
    },
    {
        "id": "S19",
        "query": "Quelle est la durée de garantie du ThinkPad E14 ?",
        "expected_facts": ["36 mois"],
        "live": True,
    },
    {
        "id": "S20",
        "query": "Quel est le statut de mon colis ?",
        "expected_facts": ["suivi"],
        "live": True,
    },
    {
        "id": "S21",
        "query": "Quelle est la garantie du Dell U2723QE ?",
        "expected_facts": ["36 mois"],
        "live": True,
    },
    {
        "id": "S22",
        "query": "Le Samsung Galaxy S24 est-il en stock ?",
        "expected_facts": ["9", "799"],
        "live": True,
    },
    # --- 28 requêtes simples complémentaires (uniquement dataset_100) ---
    {
        "id": "S23",
        "query": "Quel est le prix du MacBook Air M2 ?",
        "expected_facts": ["1099"],
        "live": False,
    },
    {
        "id": "S24",
        "query": "Le Lenovo ThinkPad E14 est-il disponible ?",
        "expected_facts": ["11", "849"],
        "live": False,
    },
    {
        "id": "S25",
        "query": "Combien coûte l'ASUS Vivobook 15 ?",
        "expected_facts": ["599"],
        "live": False,
    },
    {
        "id": "S26",
        "query": "Les Apple AirPods Pro 2 sont-ils en stock ?",
        "expected_facts": ["2", "249"],
        "live": False,
    },
    {
        "id": "S27",
        "query": "Quel est le prix de l'écran LG 24MR400-B ?",
        "expected_facts": ["109"],
        "live": False,
    },
    {
        "id": "S28",
        "query": "Le Dreame D10 Plus est-il disponible ?",
        "expected_facts": ["8", "319"],
        "live": False,
    },
    {
        "id": "S29",
        "query": "Combien coûte le chargeur Anker 735 ?",
        "expected_facts": ["49"],
        "live": False,
    },
    {
        "id": "S30",
        "query": "Quel est le prix du hub Ugreen Revodok 1071 ?",
        "expected_facts": ["34"],
        "live": False,
    },
    {
        "id": "S31",
        "query": "Quels sont les frais de livraison en Belgique ?",
        "expected_facts": ["11,90", "150"],
        "live": False,
    },
    {
        "id": "S32",
        "query": "Quels sont les frais de livraison vers la Suisse ?",
        "expected_facts": ["11,90", "150"],
        "live": False,
    },
    {
        "id": "S33",
        "query": "Quels sont les frais de livraison au Luxembourg ?",
        "expected_facts": ["11,90"],
        "live": False,
    },
    {
        "id": "S34",
        "query": "Quels sont les frais de livraison vers l'Afrique ?",
        "expected_facts": ["39"],
        "live": False,
    },
    {
        "id": "S35",
        "query": "Quel est le délai de rétractation pour un retour ?",
        "expected_facts": ["30 jours"],
        "live": False,
    },
    {
        "id": "S36",
        "query": "Acceptez-vous le paiement par virement SEPA ?",
        "expected_facts": ["SEPA", "500"],
        "live": False,
    },
    {
        "id": "S37",
        "query": "Puis-je payer par Apple Pay ?",
        "expected_facts": ["Apple Pay"],
        "live": False,
    },
    {
        "id": "S38",
        "query": "Puis-je payer par Google Pay ?",
        "expected_facts": ["Google Pay"],
        "live": False,
    },
    {
        "id": "S39",
        "query": "Quels sont les horaires du support le samedi ?",
        "expected_facts": ["10:00", "14:00"],
        "live": False,
    },
    {
        "id": "S40",
        "query": "Quel est le prix du PHN-103 ?",
        "expected_facts": ["479", "Pixel 8a"],
        "live": False,
    },
    {
        "id": "S41",
        "query": "Le produit LPT-203 est-il en stock ?",
        "expected_facts": ["18", "599"],
        "live": False,
    },
    {
        "id": "S42",
        "query": "Quelle est la référence AUD-302 en stock ?",
        "expected_facts": ["35", "JBL"],
        "live": False,
    },
    {
        "id": "S43",
        "query": "Quelle est la garantie du MON-402 ?",
        "expected_facts": ["24 mois"],
        "live": False,
    },
    {
        "id": "S44",
        "query": "Quel est le prix du HOM-501 ?",
        "expected_facts": ["319", "Dreame"],
        "live": False,
    },
    {
        "id": "S45",
        "query": "Le ACC-601 est-il disponible ?",
        "expected_facts": ["50", "49"],
        "live": False,
    },
    {
        "id": "S46",
        "query": "Quelle est la garantie du casque Sony WH-1000XM5 ?",
        "expected_facts": ["24 mois"],
        "live": False,
    },
    {
        "id": "S47",
        "query": "La garantie du MacBook Air M2 dure combien de mois ?",
        "expected_facts": ["24 mois"],
        "live": False,
    },
    {
        "id": "S48",
        "query": "Où est ma commande CMD-55401 ?",
        "expected_facts": ["suivi"],
        "live": False,
    },
    {
        "id": "S49",
        "query": "Quelle est la politique de retour sous 30 jours ?",
        "expected_facts": ["30 jours", "6,90"],
        "live": False,
    },
    {
        "id": "S50",
        "query": "Quel est le poids du casque JBL Tune 770NC ?",
        "expected_facts": ["JBL", "99"],
        "live": False,
    },
]

# ---------------------------------------------------------------------------
# 2. 25 requêtes COMPLEXES (comparatifs, budget, remboursement partiel, litige)
# ---------------------------------------------------------------------------
COMPLEX_ROWS: list[dict] = [
    # --- 11 requêtes incluses dans golden_live_45 ---
    {
        "id": "C01",
        "query": (
            "Compare l'iPhone 15 128 Go et le Galaxy S24 256 Go pour un budget de 800 EUR max."
        ),
        "expected_facts": ["769", "799", "128", "256"],
        "live": True,
    },
    {
        "id": "C02",
        "query": (
            "ThinkPad E14 vs MacBook Air M2 vs ASUS Vivobook 15 : fais un "
            "tableau comparatif selon le prix, la garantie et le poids."
        ),
        "expected_facts": ["849", "1099", "599", "36 mois"],
        "live": True,
    },
    {
        "id": "C03",
        "query": (
            "Calcule le montant net à rembourser pour une rétractation "
            "volontaire sur un casque Sony WH-1000XM5 (329 EUR) en France "
            "avec accessoire manquant (décote 15 %) et frais de retour déduits."
        ),
        "expected_facts": ["279,65", "272,75", "6,90"],
        "live": True,
    },
    {
        "id": "C04",
        "query": (
            "Quel ordinateur portable me recommandes-tu pour du télétravail "
            "avec un budget maximum de 900 EUR et une bonne autonomie ?"
        ),
        "expected_facts": ["ThinkPad E14", "849", "Vivobook 15", "599"],
        "live": True,
    },
    {
        "id": "C05",
        "query": (
            "Rédige une réponse argumentée à un litige client pour une "
            "commande CMD-45892 arrivée avec emballage endommagé et "
            "accessoire manquant après une livraison express en France."
        ),
        "expected_facts": ["15 %", "express"],
        "live": True,
    },
    {
        "id": "C06",
        "query": (
            "Je souhaite équiper 3 employés en télétravail avec 3 "
            "configurations identiques (laptop, écran et hub USB-C) pour "
            "un budget total de 2 500 EUR ; propose la meilleure option."
        ),
        "expected_facts": ["599", "109", "34", "2226"],
        "live": True,
    },
    {
        "id": "C07",
        "query": (
            "J'hésite entre le PHN-101, le PHN-102 et le PHN-103. "
            "Lequel choisir selon mon budget et le stockage ?"
        ),
        "expected_facts": ["769", "799", "479"],
        "live": True,
    },
    {
        "id": "C08",
        "query": (
            "Peut-on utiliser l'Anker 735 GaNPrime 65 W avec le MacBook Air "
            "M2 et le hub Ugreen Revodok 1071 en voyage ? Compare les "
            "caractéristiques et calcule le total."
        ),
        "expected_facts": ["49", "34", "1099"],
        "live": True,
    },
    {
        "id": "C09",
        "query": (
            "Quelle différence de frais et de délai entre la livraison "
            "standard en Belgique et express en Suisse, sachant que le "
            "panier fait 160 EUR ?"
        ),
        "expected_facts": ["150", "21,90", "2 jours"],
        "live": True,
    },
    {
        "id": "C10",
        "query": (
            "Calcule le remboursement net si je retourne une De'Longhi "
            "Dedica Arte EC885 (219 EUR) en France pour rétractation sans "
            "défaut, avec frais de retour déduits."
        ),
        "expected_facts": ["212,10", "6,90"],
        "live": True,
    },
    {
        "id": "C11",
        "query": (
            "Pouvez-vous vérifier la garantie du Dell U2723QE ? Et le délai "
            "vers Douala ? Et si le virement SEPA s'applique à ce montant ?"
        ),
        "expected_facts": ["36 mois", "7 à 12 jours ouvrés", "500"],
        "live": True,
    },
    # --- 14 requêtes complexes complémentaires (uniquement dataset_100) ---
    {
        "id": "C12",
        "query": (
            "Compare le Sony WH-1000XM5, le JBL Tune 770NC et les AirPods "
            "Pro 2 selon le prix, le stock et la garantie."
        ),
        "expected_facts": ["329", "99", "249"],
        "live": False,
    },
    {
        "id": "C13",
        "query": (
            "Calcule le remboursement partiel d'un Dreame D10 Plus (319 EUR) "
            "retourné volontairement en France avec un accessoire manquant "
            "(décote 15 % + frais de retour)."
        ),
        "expected_facts": ["264,25", "6,90"],
        "live": False,
    },
    {
        "id": "C14",
        "query": (
            "Calcule le montant net remboursé sur un MacBook Air M2 "
            "(1 099 EUR) retourné volontairement en France avec emballage "
            "endommagé et frais de retour déduits."
        ),
        "expected_facts": ["927,25", "6,90"],
        "live": False,
    },
    {
        "id": "C15",
        "query": (
            "Je veux un setup écran + chargeur + hub USB-C sous un budget "
            "de 650 EUR. Compare les options et donne le total exact."
        ),
        "expected_facts": ["549", "49", "34", "632"],
        "live": False,
    },
    {
        "id": "C16",
        "query": (
            "Rédige un email de réclamation pour un client dont le Xiaomi "
            "Redmi Note 13 Pro est en rupture de stock alors qu'il voulait "
            "une alternative disponible sous 500 EUR."
        ),
        "expected_facts": ["Pixel 8a", "479", "22"],
        "live": False,
    },
    {
        "id": "C17",
        "query": (
            "Compare les délais et frais de livraison entre France, UE et "
            "Cameroun pour un panier de 100 EUR en standard et express."
        ),
        "expected_facts": ["75", "11,90", "39", "65"],
        "live": False,
    },
    {
        "id": "C18",
        "query": (
            "Quel pack smartphone + casque + chargeur conseilles-tu avec "
            "un budget maximum de 650 EUR ? Donne le calcul détaillé."
        ),
        "expected_facts": ["479", "99", "49", "627"],
        "live": False,
    },
    {
        "id": "C19",
        "query": (
            "Compare le Dell U2723QE et le LG 24MR400-B pour un poste de "
            "télétravail, en précisant la différence de garantie et de stock."
        ),
        "expected_facts": ["549", "109", "36 mois", "24 mois"],
        "live": False,
    },
    {
        "id": "C20",
        "query": (
            "Calcule le total exact livré au Cameroun en standard pour un "
            "écran LG 24MR400-B et un hub Ugreen Revodok 1071."
        ),
        "expected_facts": ["109", "34", "39", "182"],
        "live": False,
    },
    {
        "id": "C21",
        "query": (
            "Un client souhaite retourner un iPhone 15 (769 EUR) après 12 "
            "jours par simple rétractation en France. Calcule son "
            "remboursement net et explique la procédure."
        ),
        "expected_facts": ["762,10", "6,90", "30 jours"],
        "live": False,
    },
    {
        "id": "C22",
        "query": (
            "Rédige une réponse SAV à un litige concernant une De'Longhi "
            "EC885 reçue défectueuse après 10 jours : indique si les frais "
            "de retour sont à la charge du client ou de la boutique."
        ),
        "expected_facts": ["gratuit", "30 jours"],
        "live": False,
    },
    {
        "id": "C23",
        "query": (
            "Compare le Samsung Galaxy S24 + JBL Tune 770NC + Anker 735 "
            "avec un budget de 1 000 EUR maximum et vérifie la disponibilité "
            "de chaque produit."
        ),
        "expected_facts": ["799", "99", "49", "947"],
        "live": False,
    },
    {
        "id": "C24",
        "query": (
            "Si j'achète un ThinkPad E14, un JBL Tune 770NC et un hub "
            "Ugreen Revodok 1071, quel est le total exact et ai-je droit "
            "au virement SEPA et au paiement PayPal en 4x ?"
        ),
        "expected_facts": ["849", "99", "34", "982", "SEPA"],
        "live": False,
    },
    {
        "id": "C25",
        "query": (
            "Calcule le montant net remboursé sur une De'Longhi EC885 "
            "(219 EUR) retournée volontairement en France avec accessoire "
            "manquant (décote 15 %) et frais de retour déduits."
        ),
        "expected_facts": ["179,25", "6,90"],
        "live": False,
    },
]

# ---------------------------------------------------------------------------
# 3. 15 REFORMULATIONS EXACTES (doivent déclencher un CACHE HIT légitime)
# ---------------------------------------------------------------------------
PARAPHRASE_ROWS: list[dict] = [
    # --- 7 incluses dans golden_live_45 (graines S01..S07) ---
    {
        "id": "P01",
        "query": ("Combien de temps prend la livraison en France métropolitaine ?"),
        "is_paraphrase_of": "S01",
        "expected_facts": ["2 à 4 jours ouvrés"],
        "live": True,
    },
    {
        "id": "P02",
        "query": "Quelle est la procédure pour renvoyer un article acheté ?",
        "is_paraphrase_of": "S02",
        "expected_facts": ["30 jours"],
        "live": True,
    },
    {
        "id": "P03",
        "query": "Puis-je régler mes achats avec PayPal ?",
        "is_paraphrase_of": "S03",
        "expected_facts": ["PayPal"],
        "live": True,
    },
    {
        "id": "P04",
        "query": "À quelles heures le service client est-il joignable ?",
        "is_paraphrase_of": "S04",
        "expected_facts": ["09:00", "18:00"],
        "live": True,
    },
    {
        "id": "P05",
        "query": "Combien de temps dure la garantie sur un iPhone 15 ?",
        "is_paraphrase_of": "S05",
        "expected_facts": ["24 mois"],
        "live": True,
    },
    {
        "id": "P06",
        "query": "Combien coûte le casque Sony WH-1000XM5 ?",
        "is_paraphrase_of": "S06",
        "expected_facts": ["329"],
        "live": True,
    },
    {
        "id": "P07",
        "query": "Avez-vous encore du stock pour le Google Pixel 8a ?",
        "is_paraphrase_of": "S07",
        "expected_facts": ["22"],
        "live": True,
    },
    # --- 8 reformulations complémentaires (dataset_100) ---
    {
        "id": "P08",
        "query": "Comment puis-je payer sur votre boutique ?",
        "is_paraphrase_of": "S13",
        "expected_facts": ["Visa", "PayPal"],
        "live": False,
    },
    {
        "id": "P09",
        "query": "Combien de mois est garantie la De'Longhi EC885 ?",
        "is_paraphrase_of": "S14",
        "expected_facts": ["24 mois"],
        "live": False,
    },
    {
        "id": "P10",
        "query": "Le Xiaomi Redmi Note 13 Pro est-il encore disponible ?",
        "is_paraphrase_of": "S15",
        "expected_facts": ["0", "rupture"],
        "live": False,
    },
    {
        "id": "P11",
        "query": "Les frais de port en France sont-ils offerts dès 75 € ?",
        "is_paraphrase_of": "S16",
        "expected_facts": ["75"],
        "live": False,
    },
    {
        "id": "P12",
        "query": "Combien coûte le JBL Tune 770NC sur la boutique ?",
        "is_paraphrase_of": "S18",
        "expected_facts": ["99"],
        "live": False,
    },
    {
        "id": "P13",
        "query": "Combien de temps est garanti le ThinkPad E14 ?",
        "is_paraphrase_of": "S19",
        "expected_facts": ["36 mois"],
        "live": False,
    },
    {
        "id": "P14",
        "query": "Quelle est la durée de garantie du Dell U2723QE ?",
        "is_paraphrase_of": "S21",
        "expected_facts": ["36 mois"],
        "live": False,
    },
    {
        "id": "P15",
        "query": "Avez-vous le Samsung Galaxy S24 en stock ?",
        "is_paraphrase_of": "S22",
        "expected_facts": ["9"],
        "live": False,
    },
]

# ---------------------------------------------------------------------------
# 4. 10 PIÈGES SÉMANTIQUES (entités proches — doivent déclencher un MISS)
# ---------------------------------------------------------------------------
TRAP_ROWS: list[dict] = [
    # --- 5 inclus dans golden_live_45 (graines S05, S08, S09, S10, S11) ---
    {
        "id": "T01",
        "query": "Quelle est la garantie du Galaxy S24 ?",
        "must_not_cache_hit_with": "S05",
        "expected_facts": ["24 mois"],
        "live": True,
    },
    {
        "id": "T02",
        "query": "Quel est le prix du PHN-102 ?",
        "must_not_cache_hit_with": "S08",
        "expected_facts": ["799", "Galaxy S24"],
        "live": True,
    },
    {
        "id": "T03",
        "query": "Quels sont les délais de livraison à Douala ?",
        "must_not_cache_hit_with": "S09",
        "expected_facts": ["7 à 12 jours ouvrés", "39"],
        "live": True,
    },
    {
        "id": "T04",
        "query": "Le paiement en 4x est-il disponible dès 500 EUR ?",
        "must_not_cache_hit_with": "S10",
        "expected_facts": ["PayPal", "100"],
        "live": True,
    },
    {
        "id": "T05",
        "query": "Où est ma commande CMD-99999 ?",
        "must_not_cache_hit_with": "S11",
        "expected_facts": ["suivi"],
        "live": True,
    },
    # --- 5 pièges complémentaires (dataset_100) ---
    {
        "id": "T06",
        "query": "L'iPhone 15 256 Go est-il disponible ?",
        "must_not_cache_hit_with": "S12",
        "expected_facts": ["128"],
        "live": False,
    },
    {
        "id": "T07",
        "query": "Quels sont les délais de livraison en Belgique ?",
        "must_not_cache_hit_with": "S01",
        "expected_facts": ["4 à 6 jours ouvrés"],
        "live": False,
    },
    {
        "id": "T08",
        "query": "Quelle est la garantie du MacBook Air M2 ?",
        "must_not_cache_hit_with": "S19",
        "expected_facts": ["24 mois"],
        "live": False,
    },
    {
        "id": "T09",
        "query": "Comment retourner un article sous 14 jours ?",
        "must_not_cache_hit_with": "S02",
        "expected_facts": ["30 jours"],
        "live": False,
    },
    {
        "id": "T10",
        "query": "Quel est le prix du JBL Tune 770NC ?",
        "must_not_cache_hit_with": "S06",
        "expected_facts": ["99"],
        "live": False,
    },
]


def _assemble_dataset() -> list[dict]:
    rows: list[dict] = []
    for item in SIMPLE_ROWS:
        rows.append(
            {
                "id": item["id"],
                "query": item["query"],
                "category": "simple",
                "expected_tier": "simple",
                "expected_route": "simple",
                "is_paraphrase_of": None,
                "must_not_cache_hit_with": None,
                "expected_facts": item["expected_facts"],
                "in_golden_live_45": item["live"],
            }
        )
    for item in COMPLEX_ROWS:
        rows.append(
            {
                "id": item["id"],
                "query": item["query"],
                "category": "complex",
                "expected_tier": "complex",
                "expected_route": "complex",
                "is_paraphrase_of": None,
                "must_not_cache_hit_with": None,
                "expected_facts": item["expected_facts"],
                "in_golden_live_45": item["live"],
            }
        )
    for item in PARAPHRASE_ROWS:
        rows.append(
            {
                "id": item["id"],
                "query": item["query"],
                "category": "paraphrase",
                "expected_tier": "simple",
                "expected_route": "cache",
                "is_paraphrase_of": item["is_paraphrase_of"],
                "must_not_cache_hit_with": None,
                "expected_facts": item["expected_facts"],
                "in_golden_live_45": item["live"],
            }
        )
    for item in TRAP_ROWS:
        rows.append(
            {
                "id": item["id"],
                "query": item["query"],
                "category": "semantic_trap",
                "expected_tier": "simple",
                "expected_route": "simple",
                "is_paraphrase_of": None,
                "must_not_cache_hit_with": item["must_not_cache_hit_with"],
                "expected_facts": item["expected_facts"],
                "in_golden_live_45": item["live"],
            }
        )
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(content, encoding="utf-8")


def main() -> int:
    full_rows = _assemble_dataset()
    live_rows = [r for r in full_rows if r["in_golden_live_45"]]
    _write_jsonl(FULL_PATH, full_rows)
    _write_jsonl(LIVE_PATH, live_rows)
    print(f"Généré {FULL_PATH.name} : {len(full_rows)} lignes")
    print(f"Généré {LIVE_PATH.name} : {len(live_rows)} lignes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
