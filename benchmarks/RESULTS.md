# Benchmark A/B — `routefin-ai`

> Généré le **2026-12-24 01:07 UTC** | Registre : `2026-12-v2` (mis à jour le `2026-12-23`)

## 1. Grille Shadow Pricing (`config/models.yaml`)

| Tier | Modèle commercial de référence | Input ($/1M) | Output ($/1M) | Vérifié le |
| :--- | :--- | :--- | :--- | :--- |
| `simple` | `google/gemini-3.5-flash-lite` | $0.30 | $2.50 | `2026-12-22` |
| `complex` (baseline) | `anthropic/claude-sonnet-5.6` | $2.00 | $10.00 | `2026-12-22` |

## 2. Résultats live mesurés (`golden_live_45.jsonl`)

| Métrique | Valeur |
| :--- | :--- |
| Requêtes traitées (OK / erreurs / 429) | 44 / 1 / 1 |
| Répartition cache / simple / complex | 7 / 27 / 10 |
| Cache hit rate global | 15.91 % |
| Cache hit rate (paraphrases vraies) | 7/7 (100.00 %) |
| Taux de faux positifs cache (pièges) | 0/5 (0.00 %) |
| Précision du routeur (hors paraphrases) | 37/37 (100.00 %) |
| Coût réel facturé (mode :free) | $0.000000 |
| Coût shadow Baseline (100% complexe) | $0.300284 |
| Coût shadow Optimisé | $0.140272 |
| Économie shadow | $0.160012 (53.29 %) |
| Router overhead P50 / P95 | 25.36 ms / 55.58 ms |
| Latence LLM (hors cache) P50 / P95 | 7009.01 ms / 19895.25 ms |
| Latence totale P50 / P95 | 5627.59 ms / 18703.31 ms |
| Fallbacks déclenchés | 12 |
| Requêtes à tokens estimés | 0 |
| Rappel lexical `expected_facts` (global) | 98.48 % (42/44 complets) |
| Rappel `expected_facts` (simple) | 99.02 % |
| Rappel `expected_facts` (complex) | 96.67 % |

* Chargé depuis `raw_live_45.jsonl`.

## 3. Projection simulée (1 000 requêtes  calibrée live) · 50/25/15/10

| Métrique | Valeur |
| :--- | :--- |
| Requêtes traitées (OK / erreurs / 429) | 1000 / 0 / 0 |
| Répartition cache / simple / complex | 150 / 600 / 250 |
| Cache hit rate global | 15.00 % |
| Cache hit rate (paraphrases vraies) | 150/150 (100.00 %) |
| Taux de faux positifs cache (pièges) | 0/100 (0.00 %) |
| Précision du routeur (hors paraphrases) | 850/850 (100.00 %) |
| Coût réel facturé (mode :free) | N/A (projection) |
| Coût shadow Baseline (100% complexe) | $7.007044 |
| Coût shadow Optimisé | $3.387844 |
| Économie shadow | $3.619200 (51.65 %) |
| Router overhead P50 / P95 | 25.37 ms / 56.43 ms |
| Latence LLM (hors cache) P50 / P95 | 7009.01 ms / 24150.43 ms |
| Latence totale P50 / P95 | 5679.74 ms / 18832.18 ms |
| Fallbacks déclenchés | 0 |
| Requêtes à tokens estimés | 0 |

* Calibrée sur 44 requêtes live réussies (seed=42, P(hit|paraphrase)=100.00%, P(FP|trap)=0.00%).

## 4. Visualisations

![Coût shadow cumulé Baseline vs Optimisé](chart_cumulative_cost.png)

![Décomposition latence P50/P95 par route](chart_latency_breakdown.png)

## 5. Audit qualitatif (échantillon `Simple` vs `Complexe`)

| ID | Route | Modèle | Faits (`ok/total`) | Manquants | Extrait réponse |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `S01` | `simple` | `liquid/lfm-3-1.7b:free` | 3/3 | — | En France métropolitaine : - **Standard** : 2 à 4 jours ouvrés (6,90 EUR, gratuit dès 75,00 EUR) - * |
| `S02` | `simple` | `liquid/lfm-3-1.7b:free` | 1/1 | — | **Retour d’un article (30 jours)** - **Période** : 30 jours à partir de la date d’achat. - **Retour  |
| `S03` | `simple` | `nvidia/nemotron-3.5-lightning:free` | 2/3 | 4x | Oui, nous acceptons PayPal. Le paiement en 4 fois est disponible dès 100 EUR d'achat. |
| `C01` | `complex` | `nvidia/nemotron-3.5-super-vl:free` | 4/4 | — | Les deux modèles sont compatibles avec un budget de 800 EUR max. \| Critère \| iPhone 15 128 Go (PHN-1 |
| `C02` | `complex` | `nvidia/nemotron-3.5-super-vl:free` | 4/4 | — | \| Modèle \| Référence \| Prix \| Garantie \| Poids \| \|---\|---\|---\|---\|---\| \| Lenovo ThinkPad E14 Gen 5 1 |
| `C03` | `complex` | `nvidia/nemotron-3.5-super-vl:free` | 3/3 | — | Montant net à rembourser : **272,75 EUR** Détail du calcul : - Prix produit : 329,00 EUR - Décote ac |

## 6. Méthodologie & Limites assumées

* **Conservatisme baseline :** pour les requêtes `simple`, la baseline réemploie le même volume de tokens facturé au tarif `complex` (un modèle complexe générant souvent plus de tokens, l'économie réelle peut varier).
* **Exécution `:free` vs Shadow Pricing :** le coût réel facturé sur OpenRouter `:free` est de `$0.00` ; les économies affichées projettent les tokens réellement mesurés aux tarifs API commerciaux cités ci-dessus.
* **Proxys qualitatifs :** le rappel lexical sur `expected_facts` vérifie la présence factuelle des montants/délais/stocks, mais ne remplace pas une relecture humaine du raisonnement et du ton sur les litiges complexes.
* **Sources tarifaires :** [simple](https://benchlm.ai/google/api-pricing) · [complex](https://platform.claude.com/docs/en/about-claude/pricing).
