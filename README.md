# routefin-ai

**[English](README.md) | [Français](README.fr.md)**

[![CI](https://github.com/caleboth2/routefin-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/caleboth2/routefin-ai/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Redis 8](https://img.shields.io/badge/Redis-8-DC382D?logo=redis&logoColor=white)
![SQLite](https://img.shields.io/badge/FinOps%20Ledger-SQLite-003B57?logo=sqlite&logoColor=white)

Production-grade **LLM routing, entity-guarded semantic caching, and FinOps observability gateway** built with FastAPI, Redis 8, SQLite, and `structlog`.

It routes French e-commerce support queries across three execution paths — **Redis 8 semantic cache**, **lightweight `simple` tier**, and **reasoning `complex` tier** — while preventing false cache hits with deterministic entity validation, enforcing strict `:free` cost guardrails, and tracking every dollar saved via commercial **Shadow Pricing** in exact `Decimal` arithmetic.

---

## Key Measured Results (`2026-12-v2`, `2026-12-24`)

Executed live end-to-end through Docker (`routefin-api` + `redis:8` + OpenRouter `:free`) on [`benchmarks/golden_live_45.jsonl`](benchmarks/golden_live_45.jsonl) (`44/45` succeeded, `1` upstream cascade failure on `C06`), then extrapolated across `1,000` stratified queries (`50/25/15/10`, `seed=42`).

| Metric | Live Run (`golden_live_45`) | Simulated (`N = 1,000`, live-calibrated) |
| :--- | :--- | :--- |
| Requests (`OK / error / 429`) | `44 / 1 / 1` | `1,000 / 0 / 0` (see caveats) |
| Route split (`cache / simple / complex`) | `7 / 27 / 10` | `150 / 600 / 250` |
| Overall cache hit rate | `15.91%` (`7/44`) | `15.00%` (`150/1,000`) |
| True paraphrase hit rate | **`7/7` (`100.00%`)*** | `150/150` (`100.00%`) |
| Cache false-positive rate (semantic traps) | **`0/5` (`0.00%`)*** | `0/100` (`0.00%`) |
| Router accuracy (non-paraphrase) | **`37/37` (`100.00%`)** | `850/850` (`100.00%`) |
| Actual billed cost (OpenRouter `:free`) | `$0.000000` | N/A (projection) |
| Baseline shadow cost (`100% complex`) | `$0.300284` | `$7.007044` |
| Optimized shadow cost | `$0.140272` | `$3.387844` |
| **Shadow savings** | **`$0.160012` (`53.29%`)** | **`$3.619200` (`51.65%`)** |
| Router overhead (`P50 / P95`) | `25.36 ms / 55.58 ms` | `25.37 ms / 56.43 ms` |
| LLM latency, excl. cache (`P50 / P95`) | `7,009.01 ms / 19,895.25 ms` | `7,009.01 ms / 24,150.43 ms` |
| Total E2E latency (`P50 / P95`) | `5,627.59 ms / 18,703.31 ms` | `5,679.74 ms / 18,832.18 ms` |
| Fallbacks triggered | `12` (`44.4%` of `simple` tier) | `0` (not simulated; fallback token bloat is included) |
| Rows with estimated tokens | **`0`** | `0` |
| Lexical fact recall (`expected_facts`, macro) | `98.48%` (`42/44` complete; `84/86` micro) | — |

\* *Small-sample honesty:* on `n = 5`, `0/5` false positives corresponds to a 95% Clopper-Pearson upper bound of `45.1%` (one-sided) / `52.2%` (two-sided). On `n = 7`, `7/7` hits corresponds to a 95% two-sided lower bound of `59.0%`.

### Savings Breakdown (SQLite Ledger, `44` OK requests)

* **Model routing (`simple` vs `complex`, `n = 27`):** `$0.122782` saved (**`76.7%`** of total savings).
* **Semantic cache (`redis:8`, `n = 7`):** `$0.037232` saved (**`23.3%`** of total savings).
* *(Minor `$0.000001–0.000002` difference vs. `RESULTS.md` stems from per-row 6-decimal display rounding.)*

### Per-Route Latency (`live`, `n = 44`)

| Route | Count | Overhead `P50 / P95` | LLM Latency `P50 / P95` | Total `P50 / P95` |
| :--- | :--- | :--- | :--- | :--- |
| `cache` (`redis:8`) | `7` | `22.9 ms / 42.1 ms` | `0.0 ms / 0.0 ms` | **`22.9 ms / 42.1 ms`** (~`243×` faster than `simple` P50, ~`507×` vs `complex` P50) |
| `simple` | `27` | `24.4 ms / 40.3 ms` | `5,522.2 ms / 10,129.3 ms` | `5,560.5 ms / 10,153.3 ms` |
| `complex` | `10` | `38.6 ms / 59.9 ms` | `11,558.0 ms / 25,314.8 ms` | `11,599.5 ms / 25,327.1 ms` |

![Cumulative shadow cost: baseline vs optimized](benchmarks/chart_cumulative_cost.png)

![Latency breakdown P50/P95 by route](benchmarks/chart_latency_breakdown.png)

---

## Three Engineering Findings Worth Reading

Most LLM-router demos stop at a headline "% saved." Auditing the raw telemetry exposed three much more important production lessons:

### 1. Vector Similarity Alone Fails on E-Commerce Entities
At `CACHE_DISTANCE_THRESHOLD=0.22`, cosine distances of **true paraphrases** (`0.0580` to `0.2086`) **completely overlap** with **semantic traps** (`0.0232` to `0.2073`):

* `P02` (*true return-policy paraphrase*) scored **`0.208623`** — farther than `T01` (*Galaxy S24* vs *iPhone 15* warranty trap) at **`0.207257`**.
* `T02` (`PHN-102` vs `PHN-101`) scored **`0.023156`** and `T04` (`500 EUR` vs `100 EUR`) scored **`0.038922`** — both would have returned **wrong cached answers** even at an aggressive `0.10` threshold.
* Lowering the threshold to `0.10` would have dropped paraphrase recall from `7/7` (`100%`) to `3/7` (`42.9%`, missing `P02`, `P03`, `P04`, `P05`).
* Personal order queries (`S11`, `S20`, `C05`, `T05`) bypass Redis pre-embedding in **`0.2–1.1 ms`**.

**Takeaway:** High recall requires a looser distance threshold paired with a **deterministic `EntityFingerprint` gate** (`order_refs`, `skus`, `products`, `brands`, `locations`, `amounts`, `specs_or_durations`, `is_personal_order`).

### 2. Hidden `reasoning_tokens` Were the #1 Cost Driver (`83.0%` of Output)
Across the `37` successful LLM calls recorded in SQLite:

* Total input tokens: `39,301`
* Total output tokens: `18,445` (avg `498.5` / req)
  * **`reasoning_tokens`:** **`15,302` (`83.0%`, avg `413.6` / req)**
  * Visible answer tokens: `3,143` (`17.0%`, avg `84.9` / req) — **`4.87×`** more hidden thinking than visible text.
* At baseline `complex` pricing (`$2.00 / $10.00` per 1M tokens), hidden reasoning alone accounts for **`$0.153020`** — **`51.0%` of the entire live baseline (`$0.300284`)** and **`58.2%` of the 37 LLM calls (`$0.263052`)**.
* **Takeaway:** On modern reasoning-capable models, **controlling reasoning effort/budgets** outperforms caching or tier switching as the first FinOps lever (e.g., `S03` burned `335` output tokens for a 16-word answer; `S20` burned `931` output tokens and took `18.8 s`).

### 3. Free-Tier Reliability & the `C06` `60.4 s` Cascade Post-Mortem
* On the `simple` tier, primary model `liquid/lfm-3-1.7b:free` fell back to `nvidia/nemotron-3.5-lightning:free` on **`12/27` (`44.4%`)** requests, adding ~`+196` prompt tokens (`~1,131` vs `~936`, **`+21%`**) per fallback.
* `complex` succeeded `10/10` on `nvidia/nemotron-3.5-super-vl:free` with `0` fallbacks, except on `C06` (3 identical remote-work kits under `2,500 EUR`), which cascaded across all 3 models in **`60.4 s`**:
  1. `nvidia/nemotron-3.5-super-vl:free` (`31.0 s`): HTTP `200`, empty text, `finish_reason="length"` (reasoning exhausted the `2,048` token cap).
  2. `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` (`25.3 s`, after `3.2 s` gap): HTTP `200`, empty text, `finish_reason="length"`.
  3. `prime-intellect/intellect-4:free` (`0.82 s`): HTTP `429` (`upstream_provider_shared_pool`).

---

## Architecture

```mermaid
flowchart TD
    Client["Client Request<br/>POST /v1/chat/route"] --> MW["ASGI RequestContextMiddleware<br/>Validate/emit X-Request-ID + contextvars"]
    MW --> Budget["Pre-routing Budget Guardrail"]
    Budget --> Guard["EntityFingerprint<br/>(SKUs, orders, brands, amounts, locations)"]
    Guard -->|Personal order| Bypass["Bypass Cache (0.2–1.1 ms)"]
    Guard -->|General FAQ / Product| Cache["Redis 8 Semantic Cache<br/>(FastEmbed + tenant tag + cos dist ≤ 0.22)"]
    Cache -->|Hit + Entity Match| Ledger["SQLite FinOps Ledger<br/>(Decimal Shadow Pricing)"]
    Cache -->|Miss or Entity Conflict| Router["Hybrid Complexity Router<br/>N0 Regex Heuristics → N1 LLM Classifier"]
    Bypass --> Router
    Router -->|simple · max 1024 tok| SimplePool["ResilientExecutor (simple)<br/>lfm-3-1.7b → nemotron-lightning → flint-v1.1"]
    Router -->|complex · max 2048 tok| ComplexPool["ResilientExecutor (complex)<br/>nemotron-super-vl → nano-omni → intellect-4"]
    SimplePool --> CacheWrite["Store in Redis 8 (non-personal only)"]
    ComplexPool --> CacheWrite
    SimplePool --> Ledger
    ComplexPool --> Ledger
    CacheWrite --> Log["structlog Canonical JSON Event<br/>(route_request_completed + redaction)"]
    Ledger --> Log
    Log --> Resp["HTTP Response + X-Request-ID"]
```

### Core Components

| Module | Responsibility |
| :--- | :--- |
| `app/api/main.py`, `middleware.py`, `orchestrator.py` | FastAPI lifespan, pure ASGI `X-Request-ID` middleware (anti-CRLF regex validation), end-to-end orchestration pipeline |
| `app/cache/entities.py`, `semantic_cache.py` | Deterministic entity extraction (`data/catalog_fr.json`, 16 products), multi-tenant tag isolation, RedisVL `SemanticCache` with `EntityFingerprint` guard |
| `app/router/hybrid_router.py` | Level-0 regex heuristics (tuned to avoid false positives like `"Puis-je..."`) with Level-1 LLM fallback for ambiguous queries |
| `app/providers/` | Provider adapter contract (`base.py`), `mock.py` (CI/offline), OpenRouter client, `ResilientExecutor` (`resilience.py`: rate limiter, Tenacity retries, circuit breaker, `client` vs `provider` error origin) |
| `app/finops/` & `config/models.yaml` | Exact `Decimal` cost calculator (`calculator.py`), SQLite ledger (`ledger.py`), versioned registry (`2026-12-v2`) with strict `:free` verification and commercial shadow-pricing references |
| `app/core/config.py`, `logging.py` | `pydantic-settings` config, `structlog` + stdlib unification (`ProcessorFormatter`), JSON mode in Docker/prod, recursive secret/PII scrubbing (preserves `tokens_in`/`tokens_out`/`reasoning_tokens`, hashes query with 12-char SHA-256) |
| `benchmarks/` | Deterministic dataset generator (`build_dataset.py`), Pydantic validator (`validate_dataset.py`), A/B live + Monte-Carlo runner (`run_benchmark.py`), `RESULTS.md`, and `matplotlib` charts |

---

## Model Registry & Shadow Pricing (`config/models.yaml`)

Registry version: **`2026-12-v2`** (updated `2026-12-23`, pricing verified `2026-12-22`).

* **Execution models (OpenRouter `:free`, `$0.00` billed):**
  * `simple` (`max_tokens=1024`): `liquid/lfm-3-1.7b:free` → `nvidia/nemotron-3.5-lightning:free` → `recursive/flint-v1.1:free`
  * `complex` (`max_tokens=2048`): `nvidia/nemotron-3.5-super-vl:free` → `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` → `prime-intellect/intellect-4:free`
* **Commercial Shadow Pricing benchmarks:**
  * `simple`: `google/gemini-3.5-flash-lite` — `$0.30 / 1M in`, `$2.50 / 1M out` ([source](https://benchlm.ai/google/api-pricing) — third-party aggregator)
  * `complex` (baseline): `anthropic/claude-sonnet-5.6` — `$2.00 / 1M in`, `$10.00 / 1M out` ([official docs](https://platform.claude.com/docs/en/about-claude/pricing))

> **Switching to commercial OpenAI / Gemini / paid models:** add or configure the provider adapter implementing `app/providers/base.py`, update tier model IDs and shadow pricing in `config/models.yaml`, and inject the provider key via `.env` (never committed). No routing, caching, or ledger logic changes are required.

---

## Quick Start

### 1. Run with Docker Compose

```bash
git clone [https://github.com/caleboth2/routefin-ai.git](https://github.com/caleboth2/routefin-ai.git)
cd routefin-ai
cp .env.example .env
# Edit .env: keep PROVIDER_MODE=mock for free local exploration,
# or set PROVIDER_MODE=live + OPENROUTER_API_KEY=sk-or-v1-... for live calls.
docker compose up --build -d
curl http://localhost:8000/health
```

### 2. Send a Routed Request

```bash
curl -i -X POST http://localhost:8000/v1/chat/route \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: demo-trace-01" \
  -d '{"query":"Quels sont les délais de livraison en France ?","tenant_id":"demo_shop"}'
```

*(On Windows PowerShell 5.1, encode accented JSON explicitly as UTF-8 bytes via `[System.Text.Encoding]::UTF8.GetBytes(...)` with `-ContentType "application/json; charset=utf-8"` to avoid ISO-8859-1 `400` parsing errors.)*

Sample response schema:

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

### 3. API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, Redis connectivity, `provider_mode`, `cache_threshold`, `registry_version` |
| `POST` | `/v1/chat/route` | Route a query (`query`, `tenant_id`), echo `X-Request-ID`, return answer + FinOps metadata |
| `GET` | `/v1/metrics/finops` | Aggregated counts, cache hits, shadow costs, savings, and latencies from SQLite |
| `DELETE` | `/v1/cache` | Flush semantic cache (`X-Admin-Key` required if `ADMIN_API_KEY` is set) |

### 4. Key Environment Variables

| Variable | Default / Example | Description |
| :--- | :--- | :--- |
| `APP_ENV` | `dev` / `prod` / `test` | Environment profile |
| `PROVIDER_MODE` | `mock` or `live` | Offline `MockProvider` vs live OpenRouter calls |
| `OPENROUTER_API_KEY` | `sk-or-v1-...` | OpenRouter API key (`20 RPM`, `50 req/day` on `:free`) |
| `CACHE_DISTANCE_THRESHOLD` | `0.22` | Max cosine distance for cache candidate lookup (guarded by `EntityFingerprint`) |
| `REDIS_URL` | `redis://redis:6379/0` | Redis 8 connection string |
| `LEDGER_DB_PATH` | `/app/ledger/ledger.db` | SQLite FinOps ledger path |
| `FASTEMBED_CACHE_PATH` | `/app/.fastembed_cache` | Local ONNX embedding cache path |
| `LOG_FORMAT` / `LOG_LEVEL` | `auto` (`json` in Docker) / `INFO` | Structured logging mode & verbosity |
| `ADMIN_API_KEY` | optional | Protects `DELETE /v1/cache` via `X-Admin-Key` |

---

## Reproducing Benchmarks & Tests

### Lint, Format, and CI Test Suite (Zero API Quota)

```bash
uv sync --frozen
uv run --frozen ruff check .
uv run --frozen ruff format --check .

# Optional: start local Redis 8 to run integration test instead of skipping
docker compose up -d redis
REQUIRE_REDIS=1 REDIS_URL=redis://127.0.0.1:6379/0 uv run --frozen pytest -v --strict-markers
```

GitHub Actions (`.github/workflows/ci.yml`) runs two parallel jobs — `Lint & Format (ruff)` and `Unit & Integration Tests (Redis 8)` — using `uv`, SHA-pinned actions (`actions/checkout`, `astral-sh/setup-uv`), `permissions: contents: read`, and a real `redis:8` service container. Integration tests inject a deterministic 4D `CustomVectorizer` into RedisVL so CI validates real RediSearch vector queries, tenant isolation, and entity-conflict blocking (cosine distance `0.009851` between France and Douala) **without downloading the ~220 MB ONNX model**.

### A/B Benchmark Runner

```bash
# 1. Regenerate & validate the stratified datasets (100 full + 45 live)
uv run python benchmarks/build_dataset.py
uv run python benchmarks/validate_dataset.py

# 2. Verify active OpenRouter :free models & key (0 inference quota)
uv run python scripts/check_openrouter_free.py --strict-registry

# 3. Run live benchmark (38 non-cache calls, 3.5 s pacing, incremental JSONL + --resume)
uv run python benchmarks/run_benchmark.py --mode live

# 4. Build reproducible 1,000-query projection calibrated from live measurements
uv run python benchmarks/run_benchmark.py --mode simulate --from-live benchmarks/raw_live_45.jsonl --n 1000
```

Full live output, sample answers, and methodology live in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

---

## Known Limitations & v2 Backlog

Transparency over vanity metrics:

1. **Reasoning budget control:** Hidden `reasoning_tokens` (`83.0%` of output) inflated both shadow cost and latency (`5.56 s` P50 on `simple`, `18.8 s` outlier on `S20`, `60.4 s` truncation cascade on `C06`). Next step: cap/disable reasoning on `simple` via request parameters or switch primary `simple` to a fast non-reasoning model.
2. **Non-OK ledger observability bugs (found in live audit):**
   * Failed calls currently persist `llm_latency_ms = 0.0` (hiding `C06`'s `60.4 s` wait).
   * Error paths hardcode `fallback_triggered = 1` even on client `429` rejections, and store the primary model in `actual_model` instead of the last attempted model (`prime-intellect/intellect-4:free`).
   * Logger `httpx2` bypasses the `httpx`/`httpcore` `WARNING` filter in `app/core/logging.py`.
3. **Cold-start overhead:** The first uncached call (`S01`) paid `397.7 ms` vs `25.3 ms` warm median (`FastEmbed` / connection warm-up not yet executed inside FastAPI `lifespan`).
4. **Statistical & baseline assumptions:** Live sample size is `44/45` (constrained by the `50 req/day` OpenRouter `:free` cap). The `1,000`-query projection excludes `C06`'s failure and sets simulated fallbacks to `0`. Baseline shadow pricing reuses the `simple` token volume at `complex` rates (conservative, since larger models often emit more tokens). The `simple` reference price links to a third-party aggregator rather than vendor docs.
5. **Entity-guard coverage:** Regex extraction handles order IDs, SKUs, products, brands, locations, amounts, and durations — not qualitative modifiers like *standard vs express*, *defective vs voluntary withdrawal*, or *EU vs non-EU*.
6. **Dataset & evaluator scope:** The `100`-query French e-commerce dataset is synthetic and curated around `data/catalog_fr.json` (`16` SKUs). Lexical `expected_facts` checks factual presence (e.g., flagged `S03` as `2/3` because `"4 fois"` did not match `"4x"`), not tone or legal completeness. Note that `C08` cleanly avoided hallucinating unavailable specs while omitting MacBook Air M2's price.
7. **Free-tier policy:** OpenRouter `:free` endpoints may impose shared-pool rate limits (`20 RPM`, `50 req/day`) and varying provider data-retention policies — never send production customer PII to `:free` endpoints.

---

## Author

Built by **Aloys Caleb Oth Bikaï** — Software & AI Systems Engineer (`github.com/caleboth2/routefin-ai`).