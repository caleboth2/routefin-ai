# routefin-ai

**[English](README.md) | [Français](README.fr.md)**

[![CI](https://github.com/caleboth2/routefin-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/caleboth2/routefin-ai/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Redis 8](https://img.shields.io/badge/Redis-8-DC382D?logo=redis&logoColor=white)
![SQLite](https://img.shields.io/badge/FinOps%20Ledger-SQLite-003B57?logo=sqlite&logoColor=white)

Passerelle de production dédiée au **routage LLM hybride, au cache sémantique sécurisé par empreinte d'entités et à l'observabilité FinOps**, construite avec FastAPI, Redis 8, SQLite et `structlog`.

Elle oriente des requêtes SAV e-commerce en français sur trois chemins — **cache sémantique Redis 8**, **tier léger `simple`** et **tier raisonnement `complex`** — tout en bloquant les faux positifs par validation déterministe des entités, en imposant un garde-fou strict `:free`, et en comptabilisant chaque dollar économisé via du **Shadow Pricing** commercial calculé en arithmétique `Decimal` exacte.

---

## Résultats mesurés (`2026-12-v2`, `2026-12-24`)

Campagne live exécutée de bout en bout via Docker (`routefin-api` + `redis:8` + OpenRouter `:free`) sur [`benchmarks/golden_live_45.jsonl`](benchmarks/golden_live_45.jsonl) (`44/45` réussites, `1` échec amont en cascade sur `C06`), puis projetée sur `1 000` requêtes stratifiées (`50/25/15/10`, `seed=42`).

| Métrique | Run live (`golden_live_45`) | Projection simulée (`N = 1 000`, calibrée live) |
| :--- | :--- | :--- |
| Requêtes (`OK / erreurs / 429`) | `44 / 1 / 1` | `1 000 / 0 / 0` (voir limites) |
| Répartition (`cache / simple / complex`) | `7 / 27 / 10` | `150 / 600 / 250` |
| Cache hit rate global | `15,91 %` (`7/44`) | `15,00 %` (`150/1 000`) |
| Hit rate sur vraies paraphrases | **`7/7` (`100,00 %`)*** | `150/150` (`100,00 %`) |
| Faux positifs cache (pièges sémantiques) | **`0/5` (`0,00 %`)*** | `0/100` (`0,00 %`) |
| Précision du routeur (hors paraphrases) | **`37/37` (`100,00 %`)** | `850/850` (`100,00 %`) |
| Coût réel facturé (mode `:free`) | `$0.000000` | N/A (projection) |
| Coût shadow Baseline (`100 % complex`) | `$0.300284` | `$7.007044` |
| Coût shadow Optimisé | `$0.140272` | `$3.387844` |
| **Économie shadow** | **`$0.160012` (`53,29 %`)** | **`$3.619200` (`51,65 %`)** |
| Router overhead (`P50 / P95`) | `25,36 ms / 55,58 ms` | `25,37 ms / 56,43 ms` |
| Latence LLM, hors cache (`P50 / P95`) | `7 009,01 ms / 19 895,25 ms` | `7 009,01 ms / 24 150,43 ms` |
| Latence totale E2E (`P50 / P95`) | `5 627,59 ms / 18 703,31 ms` | `5 679,74 ms / 18 832,18 ms` |
| Fallbacks déclenchés | `12` (`44,4 %` du tier `simple`) | `0` (non simulés ; le surcoût tokens reste intégré) |
| Requêtes à tokens estimés | **`0`** | `0` |
| Rappel lexical `expected_facts` (macro) | `98,48 %` (`42/44` complets ; `84/86` micro) | — |

\* *Transparence statistique :* sur `n = 5`, `0/5` faux positifs correspond à une borne supérieure Clopper-Pearson à 95 % de `45,1 %` (unilatérale) / `52,2 %` (bilatérale). Sur `n = 7`, `7/7` hits donne une borne inférieure bilatérale à 95 % de `59,0 %`.

### Décomposition des économies (Ledger SQLite, `44` requêtes OK)

* **Routage de modèles (`simple` vs `complex`, `n = 27`) :** `$0.122782` économisés (**`76,7 %`** du gain total).
* **Cache sémantique (`redis:8`, `n = 7`) :** `$0.037232` économisés (**`23,3 %`** du gain total).
* *(L'écart mineur de `$0.000001–0.000002` face à `RESULTS.md` provient des arrondis par ligne à 6 décimales.)*

### Latence par route (`live`, `n = 44`)

| Route | Volume | Overhead `P50 / P95` | Latence LLM `P50 / P95` | Total `P50 / P95` |
| :--- | :--- | :--- | :--- | :--- |
| `cache` (`redis:8`) | `7` | `22,9 ms / 42,1 ms` | `0,0 ms / 0,0 ms` | **`22,9 ms / 42,1 ms`** (~`243×` plus rapide que `simple` P50, ~`507×` vs `complex` P50) |
| `simple` | `27` | `24,4 ms / 40,3 ms` | `5 522,2 ms / 10 129,3 ms` | `5 560,5 ms / 10 153,3 ms` |
| `complex` | `10` | `38,6 ms / 59,9 ms` | `11 558,0 ms / 25 314,8 ms` | `11 599,5 ms / 25 327,1 ms` |

![Coût shadow cumulé : baseline vs optimisé](benchmarks/chart_cumulative_cost.png)

![Décomposition latence P50/P95 par route](benchmarks/chart_latency_breakdown.png)

---

## Trois enseignements d'ingénierie tirés des données réelles

La plupart des démos de routage s'arrêtent à un « % économisé » flatteur. L'audit des logs bruts et du Ledger SQLite révèle trois leçons nettement plus utiles en production :

### 1. La distance cosinus seule échoue sur les entités e-commerce
Au seuil `CACHE_DISTANCE_THRESHOLD=0.22`, les distances des **vraies paraphrases** (`0,0580` à `0,2086`) et celles des **pièges sémantiques** (`0,0232` à `0,2073`) se **chevauchent totalement** :

* `P02` (*vraie reformulation sur les retours*) est à **`0,208623`** — plus éloignée que `T01` (*garantie Galaxy S24* vs *iPhone 15*) à **`0,207257`**.
* `T02` (`PHN-102` vs `PHN-101`) est à **`0,023156`** et `T04` (`500 EUR` vs `100 EUR`) à **`0,038922`** : les deux auraient déclenché de **faux cache hits** même avec un seuil strict à `0,10`.
* Abaisser le seuil à `0,10` aurait fait chuter le rappel de `7/7` (`100 %`) à `3/7` (`42,9 %`, perte de `P02`, `P03`, `P04` et `P05`).
* Les requêtes de suivi personnel (`S11`, `S20`, `C05`, `T05`) court-circuitent Redis avant même l'embedding en **`0,2–1,1 ms`**.

**Conclusion :** concilier rappel élevé et fiabilité impose un seuil plus souple couplé à un **garde-fou déterministe `EntityFingerprint`** (`order_refs`, `skus`, `products`, `brands`, `locations`, `amounts`, `specs_or_durations`, `is_personal_order`).

### 2. Les `reasoning_tokens` cachés sont le poste n° 1 de dépense (`83,0 %` des sorties)
Sur les `37` appels LLM réussis enregistrés dans SQLite :

* Tokens d'entrée : `39 301`
* Tokens de sortie : `18 445` (moyenne `498,5` / req)
  * **`reasoning_tokens` :** **`15 302` (`83,0 %`, moyenne `413,6` / req)**
  * Tokens visibles : `3 143` (`17,0 %`, moyenne `84,9` / req) — **`4,87×`** plus de réflexion invisible que de texte utile.
* Au tarif baseline `complex` (`$2,00 / $10,00` par million), ces tokens de réflexion pèsent à eux seuls **`$0.153020`**, soit **`51,0 %` de la facture baseline totale (`$0.300284`)** et **`58,2 %` des 37 appels LLM (`$0.263052`)**.
* **Conclusion :** sur des modèles à raisonnement activé, **maîtriser le budget de réflexion** constitue le tout premier levier FinOps (ex. `S03` consomme `335` tokens de sortie pour 16 mots ; `S20` monte à `931` tokens et `18,8 s`).

### 3. Fiabilité `:free` & post-mortem de la cascade `C06` (`60,4 s`)
* Sur le tier `simple`, le modèle primaire `liquid/lfm-3-1.7b:free` a basculé vers `nvidia/nemotron-3.5-lightning:free` sur **`12/27` (`44,4 %`)** requêtes, ajoutant ~`+196` tokens d'entrée (`~1 131` vs `~936`, **`+21 %`**) par fallback.
* `complex` a réussi `10/10` sur `nvidia/nemotron-3.5-super-vl:free` sans fallback, sauf sur `C06` (3 postes identiques sous `2 500 EUR`), qui a chuté sur les 3 modèles en **`60,4 s`** :
  1. `nvidia/nemotron-3.5-super-vl:free` (`31,0 s`) : HTTP `200`, texte vide, `finish_reason="length"` (budget `2 048` saturé par le raisonnement).
  2. `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` (`25,3 s`, après `3,2 s`) : HTTP `200`, texte vide, `finish_reason="length"`.
  3. `prime-intellect/intellect-4:free` (`0,82 s`) : HTTP `429` (`upstream_provider_shared_pool`).

---

## Architecture

```mermaid
flowchart TD
    Client["Requête client<br/>POST /v1/chat/route"] --> MW["Middleware ASGI RequestContextMiddleware<br/>Valide/émet X-Request-ID + contextvars"]
    MW --> Budget["Garde-fou budget pré-routage"]
    Budget --> Guard["EntityFingerprint<br/>(SKU, commandes, marques, montants, lieux)"]
    Guard -->|Commande personnelle| Bypass["Bypass Cache (0,2–1,1 ms)"]
    Guard -->|FAQ / Produit| Cache["Cache sémantique Redis 8<br/>(FastEmbed + tag tenant + dist cos ≤ 0,22)"]
    Cache -->|Hit + entités OK| Ledger["Ledger FinOps SQLite<br/>(Shadow Pricing Decimal)"]
    Cache -->|Miss ou conflit d'entité| Router["Routeur hybride de complexité<br/>Heuristiques N0 → Classifieur LLM N1"]
    Bypass --> Router
    Router -->|simple · max 1024 tok| SimplePool["ResilientExecutor (simple)<br/>lfm-3-1.7b → nemotron-lightning → flint-v1.1"]
    Router -->|complex · max 2048 tok| ComplexPool["ResilientExecutor (complex)<br/>nemotron-super-vl → nano-omni → intellect-4"]
    SimplePool --> CacheWrite["Écriture Redis 8 (hors perso)"]
    ComplexPool --> CacheWrite
    SimplePool --> Ledger
    ComplexPool --> Ledger
    CacheWrite --> Log["Événement JSON canonique structlog<br/>(route_request_completed + masquage)"]
    Ledger --> Log
    Log --> Resp["Réponse HTTP + X-Request-ID"]
```

### Briques principales

| Module | Rôle |
| :--- | :--- |
| `app/api/main.py`, `middleware.py`, `orchestrator.py` | Lifespan FastAPI, middleware ASGI pur `X-Request-ID` (validation anti-CRLF), orchestration complète |
| `app/cache/entities.py`, `semantic_cache.py` | Extraction déterministe d'entités (`data/catalog_fr.json`, 16 produits), isolation multi-tenant, `SemanticCache` RedisVL protégé par `EntityFingerprint` |
| `app/router/hybrid_router.py` | Heuristiques regex N0 (corrigées contre les faux positifs type *« Puis-je... »*) et fallback classifieur LLM N1 pour la zone grise |
| `app/providers/` | Contrat d'adaptateur (`base.py`), `mock.py` (CI/hors ligne), client OpenRouter, `ResilientExecutor` (`resilience.py` : rate limiter, Tenacity, circuit breaker, origine `client` vs `provider`) |
| `app/finops/` & `config/models.yaml` | Calculateur `Decimal` exact (`calculator.py`), Ledger SQLite (`ledger.py`), registre versionné (`2026-12-v2`) à garde-fou `:free` strict et grille Shadow Pricing |
| `app/core/config.py`, `logging.py` | Configuration `pydantic-settings`, pipeline unifié `structlog` + `logging` (`ProcessorFormatter`), JSON forcé en Docker/prod, masquage récursif secrets/PII (préserve `tokens_in`/`tokens_out`/`reasoning_tokens`, empreinte SHA-256 tronquée à 12 caractères) |
| `benchmarks/` | Générateur déterministe (`build_dataset.py`), validateur Pydantic (`validate_dataset.py`), runner A/B live + simulation (`run_benchmark.py`), `RESULTS.md` et graphiques `matplotlib` |

---

## Registre des modèles & Shadow Pricing (`config/models.yaml`)

Version du registre : **`2026-12-v2`** (mise à jour `2026-12-23`, tarifs vérifiés le `2026-12-22`).

* **Modèles d'exécution (OpenRouter `:free`, `$0.00` facturé) :**
  * `simple` (`max_tokens=1024`) : `liquid/lfm-3-1.7b:free` → `nvidia/nemotron-3.5-lightning:free` → `recursive/flint-v1.1:free`
  * `complex` (`max_tokens=2048`) : `nvidia/nemotron-3.5-super-vl:free` → `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` → `prime-intellect/intellect-4:free`
* **Références commerciales Shadow Pricing :**
  * `simple` : `google/gemini-3.5-flash-lite` — `$0.30 / 1M in`, `$2.50 / 1M out` ([source](https://benchlm.ai/google/api-pricing) — agrégateur tiers)
  * `complex` (baseline) : `anthropic/claude-sonnet-5.6` — `$2.00 / 1M in`, `$10.00 / 1M out` ([documentation officielle](https://platform.claude.com/docs/en/about-claude/pricing))

> **Basculer vers OpenAI / Gemini ou un modèle payant :** implémenter/configurer un adaptateur conforme à `app/providers/base.py`, mettre à jour les identifiants et tarifs shadow dans `config/models.yaml`, et fournir la clé via `.env`. Aucune modification du routeur, du cache ni du Ledger n'est nécessaire.

---

## Démarrage rapide

### 1. Lancer avec Docker Compose

```bash
git clone [https://github.com/caleboth2/routefin-ai.git](https://github.com/caleboth2/routefin-ai.git)
cd routefin-ai
cp .env.example .env
# Éditer .env : laisser PROVIDER_MODE=mock pour tester sans quota,
# ou définir PROVIDER_MODE=live + OPENROUTER_API_KEY=sk-or-v1-... pour du réel.
docker compose up --build -d
curl http://localhost:8000/health
```

### 2. Envoyer une requête routée

```bash
curl -i -X POST http://localhost:8000/v1/chat/route \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: demo-trace-01" \
  -d '{"query":"Quels sont les délais de livraison en France ?","tenant_id":"demo_shop"}'
```

*(Sous Windows PowerShell 5.1, encoder explicitement les chaînes accentuées en octets UTF-8 via `[System.Text.Encoding]::UTF8.GetBytes(...)` avec `-ContentType "application/json; charset=utf-8"` pour éviter les erreurs HTTP `400` liées à l'ISO-8859-1.)*

Exemple de réponse JSON :

```json
{
  "request_id": "demo-trace-01",
  "answer": "...",
  "route_taken": "simple",
  "classifier_source": "heuristic_n0",
  "model_used": "liquid/lfm-3-1.7b:free",
  "fallback_triggered": false,
  "tokens_in": 935,
  "tokens_out": 140,
  "tokens_estimated": false,
  "shadow_cost_usd": 0.000631,
  "baseline_shadow_cost_usd": 0.00327,
  "saved_usd": 0.002639,
  "router_overhead_ms": 24.5,
  "llm_latency_ms": 3128.3,
  "cache_distance": null
}
```

### 3. Endpoints exposés

| Méthode | Chemin | Rôle |
| :--- | :--- | :--- |
| `GET` | `/health` | Santé API, connexion Redis, `provider_mode`, `cache_threshold`, `registry_version` |
| `POST` | `/v1/chat/route` | Routage (`query`, `tenant_id`), renvoi de `X-Request-ID`, réponse + métriques FinOps |
| `GET` | `/v1/metrics/finops` | Agrégats SQLite (volumes, hits cache, coûts shadow, économies, latences) |
| `DELETE` | `/v1/cache` | Purge du cache sémantique (`X-Admin-Key` requis si `ADMIN_API_KEY` est défini) |

### 4. Variables d'environnement principales

| Variable | Défaut / Exemple | Description |
| :--- | :--- | :--- |
| `APP_ENV` | `dev` / `prod` / `test` | Profil d'exécution |
| `PROVIDER_MODE` | `mock` ou `live` | `MockProvider` hors ligne vs appels OpenRouter réels |
| `OPENROUTER_API_KEY` | `sk-or-v1-...` | Clé API OpenRouter (`20 RPM`, `50 req/j` en `:free`) |
| `CACHE_DISTANCE_THRESHOLD` | `0.22` | Distance cosinus max pour le cache (sécurisée par `EntityFingerprint`) |
| `REDIS_URL` | `redis://redis:6379/0` | URL de connexion Redis 8 |
| `LEDGER_DB_PATH` | `/app/ledger/ledger.db` | Chemin de la base SQLite FinOps |
| `FASTEMBED_CACHE_PATH` | `/app/.fastembed_cache` | Cache local du modèle ONNX `FastEmbed` |
| `LOG_FORMAT` / `LOG_LEVEL` | `auto` (`json` en Docker) / `INFO` | Format et niveau de journalisation |
| `ADMIN_API_KEY` | optionnel | Protège `DELETE /v1/cache` via `X-Admin-Key` |

---

## Reproduire les tests & le benchmark

### Lint, formatage et CI (`0` quota API)

```bash
uv sync --frozen
uv run --frozen ruff check .
uv run --frozen ruff format --check .

# Optionnel : lancer Redis 8 local pour exécuter le test d'intégration réel
docker compose up -d redis
REQUIRE_REDIS=1 REDIS_URL=redis://127.0.0.1:6379/0 uv run --frozen pytest -v --strict-markers
```

La CI GitHub Actions (`.github/workflows/ci.yml`) exécute deux jobs parallèles — `Lint & Format (ruff)` et `Unit & Integration Tests (Redis 8)` — avec `uv`, des actions épinglées par SHA (`actions/checkout`, `astral-sh/setup-uv`), `permissions: contents: read` et un vrai service container `redis:8`. Un `CustomVectorizer` 4D déterministe teste la recherche vectorielle RediSearch, l'isolation multi-tenant et le blocage d'entités (distance cosinus `0,009851` entre France et Douala) **sans télécharger les ~220 Mo d'ONNX**.

### Runner A/B

```bash
# 1. Régénérer et valider les datasets stratifiés (100 complet + 45 live)
uv run python benchmarks/build_dataset.py
uv run python benchmarks/validate_dataset.py

# 2. Vérifier les modèles :free actifs et la clé OpenRouter (0 quota d'inférence)
uv run python scripts/check_openrouter_free.py --strict-registry

# 3. Exécuter le benchmark live (38 appels non-cache, pacing 3,5 s, reprise --resume)
uv run python benchmarks/run_benchmark.py --mode live

# 4. Générer la projection 1 000 requêtes calibrée sur le run live
uv run python benchmarks/run_benchmark.py --mode simulate --from-live benchmarks/raw_live_45.jsonl --n 1000
```

Le rapport détaillé et l'audit qualitatif se trouvent dans [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

---

## Limites connues & backlog v2

1. **Contrôle du budget de raisonnement :** les `reasoning_tokens` (`83,0 %` des sorties) gonflent coût shadow et latence (`5,56 s` P50 sur `simple`, pointe à `18,8 s` sur `S20`, cascade `60,4 s` sur `C06`). Piste v2 : borner/désactiver le raisonnement sur `simple` ou utiliser un modèle primaire non-reasoning rapide.
2. **Bugs d'observabilité identifiés sur les échecs :**
   * `llm_latency_ms = 0.0` est enregistré en cas d'exception (masquant les `60,4 s` de `C06`).
   * `fallback_triggered = 1` est figé même sur un `429` côté client, et `actual_model` enregistre le primaire au lieu du dernier modèle tenté (`prime-intellect/intellect-4:free`).
   * Le logger `httpx2` passe au travers du filtre `WARNING` appliqué à `httpx`/`httpcore` dans `app/core/logging.py`.
3. **Démarrage à froid (`cold-start`) :** le premier appel (`S01`) coûte `397,7 ms` contre `25,3 ms` en médiane à chaud (absence de *warm-up* `FastEmbed` dans `lifespan`).
4. **Taille d'échantillon & hypothèses :** run live limité à `44/45` par le plafond `50 req/j` d'OpenRouter `:free`. La simulation `1 000` exclut l'échec `C06` et suppose `0` fallback simulé. Le Shadow Pricing baseline applique le tarif `complex` au volume de tokens `simple` (hypothèse conservatrice) et la source tarifaire `simple` renvoie vers un agrégateur tiers.
5. **Couverture d'`EntityFingerprint` :** les regex couvrent références de commande, SKU, modèles, marques, lieux, montants et durées, mais pas encore des modificateurs qualitatifs (*standard* vs *express*, *défectueux* vs *rétractation volontaire*, *UE* vs *hors UE*).
6. **Dataset & évaluation lexicale :** le dataset français de `100` requêtes est synthétique et centré sur `data/catalog_fr.json` (`16` références). Le contrôle `expected_facts` mesure la présence lexicale (faux négatif sur `S03` : `"4 fois"` vs `"4x"`), pas le ton ni la complétude juridique ; sur `C08`, le modèle a refusé d'halluciner des fiches techniques absentes mais a omis le prix du MacBook Air M2.
7. **Politiques `:free` :** les endpoints gratuits OpenRouter exposent des quotas partagés (`20 RPM`, `50 req/j`) et des règles de rétention variables — ne jamais y envoyer de données clients réelles (PII).

---

## Auteur

Développé par **Aloys Caleb Oth Bikaï** — Software & AI Systems Engineer (`github.com/caleboth2/routefin-ai`).