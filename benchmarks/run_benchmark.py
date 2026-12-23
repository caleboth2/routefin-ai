"""Benchmark A/B reproductible pour routefin-ai [CARD-13].

Modes :
    --mode live      Exécute benchmarks/golden_live_45.jsonl via l'API HTTP
                     (espacement >= 3,5 s, vérification /health + /api/v1/key,
                     sauvegarde incrémentale JSONL compatible --resume).
    --mode simulate  Projette la distribution stratifiée (50/25/15/10) sur N
                     requêtes (défaut 1 000) à partir d'un run live mesuré
                     (--from-live), ou avec --allow-synthetic explicitement.

Sorties :
    - benchmarks/raw_live_45.jsonl          (sauvegarde brute du run live)
    - benchmarks/RESULTS.md                 (live + projection bien séparés)
    - benchmarks/chart_cumulative_cost.png  (coût shadow cumulé A/B)
    - benchmarks/chart_latency_breakdown.png (décomposition P50/P95 par route)

Usage :
    uv run python benchmarks/run_benchmark.py --mode live
    uv run python benchmarks/run_benchmark.py --mode simulate \
        --from-live benchmarks/raw_live_45.jsonl --n 1000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import sys
import unicodedata
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.finops.calculator import (  # noqa: E402
    compute_token_cost,
    quantize_cost,
    round_display_usd,
)
from app.finops.ledger import percentile  # noqa: E402
from app.finops.registry import ModelRegistry, load_model_registry  # noqa: E402
from benchmarks.validate_dataset import BenchmarkRow, load_jsonl  # noqa: E402

OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
DEFAULT_LIVE_DATASET = ROOT / "benchmarks" / "golden_live_45.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "benchmarks"

STRATIFIED_SHARES: tuple[tuple[str, float], ...] = (
    ("simple", 0.50),
    ("complex", 0.25),
    ("paraphrase", 0.15),
    ("semantic_trap", 0.10),
)

DataSourceKind = Literal["live", "mock_dry_run", "simulated_from_live", "synthetic_demo"]


class LiveRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row_id: str
    category: str
    expected_tier: str
    expected_route: str
    is_paraphrase_of: str | None = None
    must_not_cache_hit_with: str | None = None
    query: str
    expected_facts: list[str]
    timestamp_utc: str
    http_status: int
    status: Literal["ok", "rate_limited", "timeout", "error"]
    provider_mode: str
    request_id: str | None = None
    route_taken: str | None = None
    classifier_source: str | None = None
    model_used: str | None = None
    fallback_triggered: bool = False
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    tokens_estimated: bool = False
    shadow_cost_usd: float = Field(default=0.0, ge=0.0)
    baseline_shadow_cost_usd: float = Field(default=0.0, ge=0.0)
    saved_usd: float = 0.0
    router_overhead_ms: float = Field(default=0.0, ge=0.0)
    llm_latency_ms: float = Field(default=0.0, ge=0.0)
    cache_distance: float | None = None
    answer: str = ""
    error_detail: str | None = None
    facts_matched: int = Field(default=0, ge=0)
    facts_total: int = Field(default=0, ge=0)
    all_facts_matched: bool = False
    missing_facts: list[str] = Field(default_factory=list)


class RouteLatencyStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int
    overhead_p50_ms: float
    overhead_p95_ms: float
    llm_p50_ms: float
    llm_p95_ms: float
    total_p50_ms: float
    total_p95_ms: float


class BenchmarkSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    data_source: DataSourceKind
    total_rows: int
    ok_rows: int
    error_rows: int
    rate_limited_rows: int
    cache_hits: int
    simple_count: int
    complex_count: int
    fallback_count: int
    estimated_token_rows: int
    overall_cache_hit_rate_pct: float
    paraphrase_total: int
    paraphrase_cache_hits: int
    paraphrase_hit_rate_pct: float
    trap_total: int
    trap_cache_hits: int
    cache_fp_rate_pct: float
    router_eval_total: int
    router_correct: int
    router_accuracy_pct: float
    total_real_cost_usd: float | None = None
    total_shadow_cost_usd: float
    total_baseline_shadow_cost_usd: float
    total_saved_usd: float
    saved_pct: float
    router_overhead_p50_ms: float
    router_overhead_p95_ms: float
    llm_latency_p50_ms: float
    llm_latency_p95_ms: float
    total_p50_ms: float
    total_p95_ms: float
    per_route_latency: dict[str, RouteLatencyStats]
    fact_recall_overall_pct: float | None = None
    fact_recall_simple_pct: float | None = None
    fact_recall_complex_pct: float | None = None
    fact_all_matched_count: int = 0
    cumulative_baseline_usd: list[float]
    cumulative_optimized_usd: list[float]
    notes: list[str] = Field(default_factory=list)


def normalize_fact_text(text: str) -> str:
    """Normalise accents, apostrophes, espaces fines, heures et pourcentages."""
    cleaned = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u00a0", " ")
        .replace("\u202f", " ")
    )
    decomposed = unicodedata.normalize("NFKD", cleaned)
    ascii_ish = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    norm = ascii_ish.lower()
    norm = re.sub(
        r"\b(\d{1,2})h(\d{2})\b",
        lambda m: f"{int(m.group(1)):02d}:{m.group(2)}",
        norm,
    )
    norm = re.sub(r"(\d)\s+%", r"\1%", norm)
    return re.sub(r"\s+", " ", norm).strip()


def _fact_variants(norm_fact: str) -> list[str]:
    variants = [norm_fact]
    if re.search(r"\d,\d", norm_fact):
        variants.append(norm_fact.replace(",", "."))
    elif re.search(r"\d\.\d", norm_fact):
        variants.append(norm_fact.replace(".", ","))
    compact = re.sub(r"(?<=\d)\s+(?=\d)", "", norm_fact)
    if compact not in variants:
        variants.append(compact)
    return variants


def fact_matches(fact: str, answer: str) -> bool:
    """Vérifie la présence déterministe d'un fait clé (nombres/dates/mots)."""
    norm_fact = normalize_fact_text(fact)
    norm_ans = normalize_fact_text(answer)
    if not norm_fact or not norm_ans:
        return False
    compact_ans = re.sub(r"(?<=\d)\s+(?=\d)", "", norm_ans)
    is_pure_number = bool(re.fullmatch(r"\d+(?:[.,]\d+)?", norm_fact))

    for variant in _fact_variants(norm_fact):
        if is_pure_number:
            pattern = rf"(?<!\d){re.escape(variant)}(?!\d)"
            if re.search(pattern, norm_ans) or re.search(pattern, compact_ans):
                return True
        elif variant in norm_ans or variant in compact_ans:
            return True
    return False


def evaluate_expected_facts(
    expected_facts: list[str],
    answer: str,
) -> tuple[int, int, bool, list[str]]:
    missing = [fact for fact in expected_facts if not fact_matches(fact, answer)]
    total = len(expected_facts)
    matched = total - len(missing)
    return matched, total, (matched == total), missing


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def load_live_records(path: Path) -> list[LiveRecord]:
    if not path.exists():
        raise FileNotFoundError(f"Fichier de résultats live introuvable : {path}")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [LiveRecord.model_validate_json(line) for line in lines]


def _append_record(path: Path, record: LiveRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")
        handle.flush()


def _pct(num: int, den: int) -> float:
    return round((num / den) * 100.0, 2) if den > 0 else 0.0


def _route_latency(rows: list[LiveRecord], route: str) -> RouteLatencyStats:
    subset = [r for r in rows if r.route_taken == route]
    overheads = [r.router_overhead_ms for r in subset]
    llms = [0.0 if route == "cache" else r.llm_latency_ms for r in subset]
    totals = [
        r.router_overhead_ms + (0.0 if route == "cache" else r.llm_latency_ms) for r in subset
    ]
    return RouteLatencyStats(
        count=len(subset),
        overhead_p50_ms=percentile(overheads, 50.0),
        overhead_p95_ms=percentile(overheads, 95.0),
        llm_p50_ms=percentile(llms, 50.0),
        llm_p95_ms=percentile(llms, 95.0),
        total_p50_ms=percentile(totals, 50.0),
        total_p95_ms=percentile(totals, 95.0),
    )


def summarize_records(
    records: list[LiveRecord],
    *,
    label: str,
    data_source: DataSourceKind,
    notes: list[str] | None = None,
) -> BenchmarkSummary:
    ok_rows = [r for r in records if r.status == "ok"]
    rl_rows = [r for r in records if r.status == "rate_limited"]
    err_rows = [r for r in records if r.status != "ok"]

    cache_hits = sum(1 for r in ok_rows if r.route_taken == "cache")
    simple_count = sum(1 for r in ok_rows if r.route_taken == "simple")
    complex_count = sum(1 for r in ok_rows if r.route_taken == "complex")

    para_rows = [r for r in ok_rows if r.category == "paraphrase"]
    para_hits = sum(1 for r in para_rows if r.route_taken == "cache")

    trap_rows = [r for r in ok_rows if r.category == "semantic_trap"]
    trap_hits = sum(1 for r in trap_rows if r.route_taken == "cache")

    router_eval_rows = [r for r in ok_rows if r.expected_route != "cache"]
    router_correct = sum(1 for r in router_eval_rows if r.route_taken == r.expected_tier)

    is_free_mode = data_source in ("live", "mock_dry_run")
    shadow_total = quantize_cost(
        sum((Decimal(str(r.shadow_cost_usd)) for r in ok_rows), start=Decimal("0"))
    )
    baseline_total = quantize_cost(
        sum(
            (Decimal(str(r.baseline_shadow_cost_usd)) for r in ok_rows),
            start=Decimal("0"),
        )
    )
    saved_total = quantize_cost(baseline_total - shadow_total)
    real_total = Decimal("0") if is_free_mode else None
    saved_pct = (
        float(((saved_total / baseline_total) * Decimal("100")).quantize(Decimal("0.01")))
        if baseline_total > 0
        else 0.0
    )

    cum_base: list[float] = []
    cum_opt: list[float] = []
    acc_base = Decimal("0")
    acc_opt = Decimal("0")
    for r in ok_rows:
        acc_base += Decimal(str(r.baseline_shadow_cost_usd))
        acc_opt += Decimal(str(r.shadow_cost_usd))
        cum_base.append(round_display_usd(acc_base))
        cum_opt.append(round_display_usd(acc_opt))

    overheads = [r.router_overhead_ms for r in ok_rows]
    llm_only = [r.llm_latency_ms for r in ok_rows if r.route_taken != "cache"]
    totals = [r.router_overhead_ms + r.llm_latency_ms for r in ok_rows]

    def _mean_recall(subset: list[LiveRecord]) -> float | None:
        scored = [r for r in subset if r.facts_total > 0]
        if not scored:
            return None
        ratio = sum(r.facts_matched / r.facts_total for r in scored) / len(scored)
        return round(ratio * 100.0, 2)

    fact_all_matched = sum(1 for r in ok_rows if r.facts_total > 0 and r.all_facts_matched)

    return BenchmarkSummary(
        label=label,
        data_source=data_source,
        total_rows=len(records),
        ok_rows=len(ok_rows),
        error_rows=len(err_rows),
        rate_limited_rows=len(rl_rows),
        cache_hits=cache_hits,
        simple_count=simple_count,
        complex_count=complex_count,
        fallback_count=sum(1 for r in ok_rows if r.fallback_triggered),
        estimated_token_rows=sum(1 for r in ok_rows if r.tokens_estimated),
        overall_cache_hit_rate_pct=_pct(cache_hits, len(ok_rows)),
        paraphrase_total=len(para_rows),
        paraphrase_cache_hits=para_hits,
        paraphrase_hit_rate_pct=_pct(para_hits, len(para_rows)),
        trap_total=len(trap_rows),
        trap_cache_hits=trap_hits,
        cache_fp_rate_pct=_pct(trap_hits, len(trap_rows)),
        router_eval_total=len(router_eval_rows),
        router_correct=router_correct,
        router_accuracy_pct=_pct(router_correct, len(router_eval_rows)),
        total_real_cost_usd=(round_display_usd(real_total) if real_total is not None else None),
        total_shadow_cost_usd=round_display_usd(shadow_total),
        total_baseline_shadow_cost_usd=round_display_usd(baseline_total),
        total_saved_usd=round_display_usd(saved_total),
        saved_pct=saved_pct,
        router_overhead_p50_ms=percentile(overheads, 50.0),
        router_overhead_p95_ms=percentile(overheads, 95.0),
        llm_latency_p50_ms=percentile(llm_only, 50.0),
        llm_latency_p95_ms=percentile(llm_only, 95.0),
        total_p50_ms=percentile(totals, 50.0),
        total_p95_ms=percentile(totals, 95.0),
        per_route_latency={
            route: _route_latency(ok_rows, route) for route in ("cache", "simple", "complex")
        },
        fact_recall_overall_pct=_mean_recall(ok_rows),
        fact_recall_simple_pct=_mean_recall([r for r in ok_rows if r.expected_tier == "simple"]),
        fact_recall_complex_pct=_mean_recall([r for r in ok_rows if r.expected_tier == "complex"]),
        fact_all_matched_count=fact_all_matched,
        cumulative_baseline_usd=cum_base,
        cumulative_optimized_usd=cum_opt,
        notes=notes or [],
    )


def _stratified_counts(n: int) -> dict[str, int]:
    """Répartit exactement N requêtes selon 50/25/15/10 (plus grand reste)."""
    exact = [(name, n * share) for name, share in STRATIFIED_SHARES]
    floors = {name: math.floor(val) for name, val in exact}
    remainder = n - sum(floors.values())
    ranked = sorted(exact, key=lambda item: item[1] - floors[item[0]], reverse=True)
    for idx in range(remainder):
        floors[ranked[idx][0]] += 1
    return floors


def simulate_projection(
    *,
    n: int,
    seed: int,
    registry: ModelRegistry,
    from_live_records: list[LiveRecord] | None = None,
    allow_synthetic: bool = False,
) -> BenchmarkSummary:
    """Projette N requêtes stratifiées depuis un run live mesuré (ou démo explicite)."""
    rng = random.Random(seed)
    simple_pricing = registry.get_tier("simple").shadow_pricing
    baseline_pricing = registry.get_tier(registry.baseline_tier).shadow_pricing
    counts = _stratified_counts(n)
    notes: list[str] = []

    if from_live_records is not None:
        ok = [r for r in from_live_records if r.status == "ok"]
        simple_pool = [r for r in ok if r.route_taken == "simple"]
        complex_pool = [r for r in ok if r.route_taken == "complex"]
        cache_pool = [r for r in ok if r.route_taken == "cache"]
        if not simple_pool or not complex_pool:
            raise ValueError(
                "Le run live doit contenir au moins 1 requête 'simple' et "
                "1 requête 'complex' réussies pour calibrer la simulation."
            )
        para_rows = [r for r in ok if r.category == "paraphrase"]
        trap_rows = [r for r in ok if r.category == "semantic_trap"]
        para_hit_prob = (
            sum(1 for r in para_rows if r.route_taken == "cache") / len(para_rows)
            if para_rows
            else 0.0
        )
        trap_fp_prob = (
            sum(1 for r in trap_rows if r.route_taken == "cache") / len(trap_rows)
            if trap_rows
            else 0.0
        )
        data_source: DataSourceKind = "simulated_from_live"
        label = f"Projection simulée ({n:,} requêtes, calibrée live)".replace(",", " ")
        notes.append(
            f"Calibrée sur {len(ok)} requêtes live réussies "
            f"(seed={seed}, P(hit|paraphrase)={para_hit_prob:.2%}, "
            f"P(FP|trap)={trap_fp_prob:.2%})."
        )
        if any(r.provider_mode == "mock" for r in ok):
            data_source = "synthetic_demo"
            label = f"DEMO SYNTHÉTIQUE ({n:,} requêtes — issue de mock)".replace(",", " ")
            notes.append(
                "ATTENTION : le fichier source contient des appels en mode 'mock', "
                "pas des mesures réelles OpenRouter."
            )
    else:
        if not allow_synthetic:
            raise ValueError(
                "--mode simulate exige --from-live <raw_live.jsonl> pour éviter "
                "toute projection non fondée. Passez --allow-synthetic uniquement "
                "pour un test de démonstration clairement étiqueté."
            )
        simple_pool = [
            LiveRecord(
                row_id="syn-s",
                category="simple",
                expected_tier="simple",
                expected_route="simple",
                query="synthetic",
                expected_facts=[],
                timestamp_utc=_utc_now_iso(),
                http_status=200,
                status="ok",
                provider_mode="synthetic",
                route_taken="simple",
                tokens_in=680,
                tokens_out=60,
                router_overhead_ms=28.0,
                llm_latency_ms=650.0,
            )
        ]
        complex_pool = [
            LiveRecord(
                row_id="syn-c",
                category="complex",
                expected_tier="complex",
                expected_route="complex",
                query="synthetic",
                expected_facts=[],
                timestamp_utc=_utc_now_iso(),
                http_status=200,
                status="ok",
                provider_mode="synthetic",
                route_taken="complex",
                tokens_in=760,
                tokens_out=320,
                router_overhead_ms=28.0,
                llm_latency_ms=2400.0,
            )
        ]
        cache_pool = [
            LiveRecord(
                row_id="syn-p",
                category="paraphrase",
                expected_tier="simple",
                expected_route="cache",
                query="synthetic",
                expected_facts=[],
                timestamp_utc=_utc_now_iso(),
                http_status=200,
                status="ok",
                provider_mode="synthetic",
                route_taken="cache",
                tokens_in=0,
                tokens_out=0,
                router_overhead_ms=32.0,
                llm_latency_ms=0.0,
            )
        ]
        para_hit_prob = 0.80
        trap_fp_prob = 0.0
        data_source = "synthetic_demo"
        label = f"DEMO SYNTHÉTIQUE ({n:,} requêtes — non mesurée)".replace(",", " ")
        notes.append(
            "ATTENTION : données synthétiques d'illustration uniquement "
            f"(seed={seed}). Remplacer via --from-live après le run OpenRouter."
        )

    categories: list[str] = []
    for cat, cnt in counts.items():
        categories.extend([cat] * cnt)
    rng.shuffle(categories)

    simulated_records: list[LiveRecord] = []
    for idx, cat in enumerate(categories, start=1):
        expected_tier = "complex" if cat == "complex" else "simple"
        expected_route = "cache" if cat == "paraphrase" else expected_tier

        if cat == "complex":
            sample = rng.choice(complex_pool)
            cost = compute_token_cost(
                tokens_in=sample.tokens_in,
                tokens_out=sample.tokens_out,
                pricing=baseline_pricing,
            )
            route_taken = "complex"
            shadow_usd = cost
            base_usd = cost
            t_in, t_out = sample.tokens_in, sample.tokens_out
            ov_ms, llm_ms = sample.router_overhead_ms, sample.llm_latency_ms
        elif cat == "paraphrase" and rng.random() < para_hit_prob:
            seed_sample = rng.choice(simple_pool)
            cache_ov = (
                rng.choice(cache_pool).router_overhead_ms
                if cache_pool
                else seed_sample.router_overhead_ms
            )
            base_usd = compute_token_cost(
                tokens_in=seed_sample.tokens_in,
                tokens_out=seed_sample.tokens_out,
                pricing=baseline_pricing,
            )
            route_taken = "cache"
            shadow_usd = Decimal("0")
            t_in, t_out = 0, 0
            ov_ms, llm_ms = cache_ov, 0.0
        elif cat == "semantic_trap" and rng.random() < trap_fp_prob:
            seed_sample = rng.choice(simple_pool)
            cache_ov = (
                rng.choice(cache_pool).router_overhead_ms
                if cache_pool
                else seed_sample.router_overhead_ms
            )
            base_usd = compute_token_cost(
                tokens_in=seed_sample.tokens_in,
                tokens_out=seed_sample.tokens_out,
                pricing=baseline_pricing,
            )
            route_taken = "cache"
            shadow_usd = Decimal("0")
            t_in, t_out = 0, 0
            ov_ms, llm_ms = cache_ov, 0.0
        else:
            sample = rng.choice(simple_pool)
            shadow_usd = compute_token_cost(
                tokens_in=sample.tokens_in,
                tokens_out=sample.tokens_out,
                pricing=simple_pricing,
            )
            base_usd = compute_token_cost(
                tokens_in=sample.tokens_in,
                tokens_out=sample.tokens_out,
                pricing=baseline_pricing,
            )
            route_taken = "simple"
            t_in, t_out = sample.tokens_in, sample.tokens_out
            ov_ms, llm_ms = sample.router_overhead_ms, sample.llm_latency_ms

        simulated_records.append(
            LiveRecord(
                row_id=f"SIM-{idx:04d}",
                category=cat,
                expected_tier=expected_tier,
                expected_route=expected_route,
                query=f"simulated:{cat}",
                expected_facts=[],
                timestamp_utc=_utc_now_iso(),
                http_status=200,
                status="ok",
                provider_mode=data_source,
                route_taken=route_taken,
                classifier_source=("semantic_cache" if route_taken == "cache" else "heuristic_n0"),
                tokens_in=t_in,
                tokens_out=t_out,
                shadow_cost_usd=round_display_usd(shadow_usd),
                baseline_shadow_cost_usd=round_display_usd(base_usd),
                saved_usd=round_display_usd(base_usd - shadow_usd),
                router_overhead_ms=ov_ms,
                llm_latency_ms=llm_ms,
            )
        )

    return summarize_records(
        simulated_records,
        label=label,
        data_source=data_source,
        notes=notes,
    )


async def fetch_openrouter_key_info(api_key: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            OPENROUTER_KEY_URL,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        resp.raise_for_status()
        return resp.json().get("data", {})


async def run_live_campaign(
    *,
    dataset_path: Path,
    api_url: str,
    raw_output_path: Path,
    tenant_id: str,
    min_interval_sec: float,
    admin_key: str | None,
    allow_mock: bool,
    resume: bool,
    clear_cache: bool,
    timeout_sec: float,
    check_key: bool,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[list[LiveRecord], dict[str, Any]]:
    rows: list[BenchmarkRow] = load_jsonl(dataset_path)
    base_url = api_url.rstrip("/")

    if check_key:
        settings = get_settings()
        if settings.has_valid_key(settings.openrouter_api_key):
            secret = settings.openrouter_api_key.get_secret_value()  # type: ignore[union-attr]
            try:
                key_info = await fetch_openrouter_key_info(secret)
                print(
                    "[OpenRouter /api/v1/key] "
                    f"is_free_tier={key_info.get('is_free_tier')} "
                    f"usage_daily=${key_info.get('usage_daily')} "
                    f"limit_remaining={key_info.get('limit_remaining')} "
                    "(note: suivi USD uniquement, pas le compteur exact 50 req/j)"
                )
            except Exception as exc:
                print(f"[WARN] Vérification /api/v1/key échouée : {exc}")

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=timeout_sec)
    try:
        health_resp = await client.get(f"{base_url}/health")
        health_resp.raise_for_status()
        health = health_resp.json()
        provider_mode = str(health.get("provider_mode", "unknown"))
        if provider_mode != "live" and not allow_mock:
            raise RuntimeError(
                f"L'API {base_url} tourne en PROVIDER_MODE={provider_mode!r}. "
                "Passez PROVIDER_MODE=live dans .env (et recréez le conteneur), "
                "ou utilisez --allow-mock pour un dry-run clairement étiqueté."
            )

        existing_records: list[LiveRecord] = []
        done_ids: set[str] = set()
        if resume and raw_output_path.exists():
            existing_records = load_live_records(raw_output_path)
            done_ids = {r.row_id for r in existing_records if r.status == "ok"}
            print(f"[RESUME] {len(done_ids)} requêtes OK déjà présentes.")
        else:
            if raw_output_path.exists():
                raw_output_path.unlink()
            if clear_cache:
                headers = {"X-Admin-Key": admin_key} if admin_key else {}
                clr = await client.delete(f"{base_url}/v1/cache", headers=headers)
                if clr.status_code not in (200, 204):
                    print(
                        f"[WARN] DELETE /v1/cache -> HTTP {clr.status_code} "
                        "(utilisation d'un tenant_id isolé recommandée)."
                    )

        records = list(existing_records)
        non_cache_calls_sent = 0
        consecutive_429 = 0

        run_tag = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        req_prefix = "mock" if provider_mode == "mock" else "bench"
        for idx, row in enumerate(rows, start=1):
            if row.id in done_ids:
                continue

            if non_cache_calls_sent > 0 and min_interval_sec > 0.0:
                await asyncio.sleep(min_interval_sec)

            try:
                resp = await client.post(
                    f"{base_url}/v1/chat/route",
                    json={"query": row.query, "tenant_id": tenant_id},
                    headers={"X-Request-ID": f"{req_prefix}-{run_tag}-{row.id.lower()}"},
                )
            except httpx.TimeoutException as exc:
                rec = LiveRecord(
                    row_id=row.id,
                    category=row.category,
                    expected_tier=row.expected_tier,
                    expected_route=row.expected_route,
                    is_paraphrase_of=row.is_paraphrase_of,
                    must_not_cache_hit_with=row.must_not_cache_hit_with,
                    query=row.query,
                    expected_facts=row.expected_facts,
                    timestamp_utc=_utc_now_iso(),
                    http_status=504,
                    status="timeout",
                    provider_mode=provider_mode,
                    error_detail=str(exc),
                    facts_total=len(row.expected_facts),
                    missing_facts=list(row.expected_facts),
                )
                records.append(rec)
                _append_record(raw_output_path, rec)
                non_cache_calls_sent += 1
                print(f"[{idx:02d}/{len(rows)}] {row.id} TIMEOUT")
                continue

            if resp.status_code == 200:
                body = resp.json()
                answer = str(body.get("answer", ""))
                matched, total, all_ok, missing = evaluate_expected_facts(
                    row.expected_facts,
                    answer,
                )
                route_taken = str(body.get("route_taken", ""))
                rec = LiveRecord(
                    row_id=row.id,
                    category=row.category,
                    expected_tier=row.expected_tier,
                    expected_route=row.expected_route,
                    is_paraphrase_of=row.is_paraphrase_of,
                    must_not_cache_hit_with=row.must_not_cache_hit_with,
                    query=row.query,
                    expected_facts=row.expected_facts,
                    timestamp_utc=_utc_now_iso(),
                    http_status=200,
                    status="ok",
                    provider_mode=provider_mode,
                    request_id=body.get("request_id"),
                    route_taken=route_taken,
                    classifier_source=body.get("classifier_source"),
                    model_used=body.get("model_used"),
                    fallback_triggered=bool(body.get("fallback_triggered", False)),
                    tokens_in=int(body.get("tokens_in", 0)),
                    tokens_out=int(body.get("tokens_out", 0)),
                    tokens_estimated=bool(body.get("tokens_estimated", False)),
                    shadow_cost_usd=float(body.get("shadow_cost_usd", 0.0)),
                    baseline_shadow_cost_usd=float(body.get("baseline_shadow_cost_usd", 0.0)),
                    saved_usd=float(body.get("saved_usd", 0.0)),
                    router_overhead_ms=float(body.get("router_overhead_ms", 0.0)),
                    llm_latency_ms=float(body.get("llm_latency_ms", 0.0)),
                    cache_distance=body.get("cache_distance"),
                    answer=answer,
                    facts_matched=matched,
                    facts_total=total,
                    all_facts_matched=all_ok,
                    missing_facts=missing,
                )
                records.append(rec)
                _append_record(raw_output_path, rec)
                consecutive_429 = 0
                if route_taken != "cache":
                    non_cache_calls_sent += 1
                print(
                    f"[{idx:02d}/{len(rows)}] {row.id} ({row.category}) -> "
                    f"{route_taken} | ov={rec.router_overhead_ms:.1f}ms "
                    f"llm={rec.llm_latency_ms:.1f}ms | facts={matched}/{total}"
                )
                continue

            status_label: Literal["rate_limited", "timeout", "error"] = "error"
            if resp.status_code == 429:
                status_label = "rate_limited"
                consecutive_429 += 1
            elif resp.status_code in (408, 504):
                status_label = "timeout"

            detail = resp.text[:240]
            rec = LiveRecord(
                row_id=row.id,
                category=row.category,
                expected_tier=row.expected_tier,
                expected_route=row.expected_route,
                is_paraphrase_of=row.is_paraphrase_of,
                must_not_cache_hit_with=row.must_not_cache_hit_with,
                query=row.query,
                expected_facts=row.expected_facts,
                timestamp_utc=_utc_now_iso(),
                http_status=resp.status_code,
                status=status_label,
                provider_mode=provider_mode,
                error_detail=detail,
                facts_total=len(row.expected_facts),
                missing_facts=list(row.expected_facts),
            )
            records.append(rec)
            _append_record(raw_output_path, rec)
            non_cache_calls_sent += 1
            print(f"[{idx:02d}/{len(rows)}] {row.id} HTTP {resp.status_code} ({status_label})")
            if "daily" in detail.lower() or "per-day" in detail.lower():
                print("[STOP] Quota quotidien épuisé : arrêt propre (reprise via --resume).")
                break
            if consecutive_429 >= 3:
                print("[STOP] 3 erreurs 429 consécutives : arrêt propre (--resume).")
                break
    finally:
        if owns_client:
            await client.aclose()

    return records, health


def generate_cost_chart(
    output_path: Path,
    *,
    live_summary: BenchmarkSummary | None,
    sim_summary: BenchmarkSummary | None,
) -> None:
    panels = [s for s in (live_summary, sim_summary) if s is not None]
    if not panels:
        return

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(6.8 * len(panels), 4.6),
        squeeze=False,
    )
    for col, summary in enumerate(panels):
        ax = axes[0][col]
        xs = list(range(1, len(summary.cumulative_baseline_usd) + 1))
        base = summary.cumulative_baseline_usd
        opt = summary.cumulative_optimized_usd

        ax.plot(xs, base, label="Baseline (100% complexe)", color="#c0392b", linewidth=2.2)
        ax.plot(xs, opt, label="Optimisé (cache + routage)", color="#1e8449", linewidth=2.2)
        ax.fill_between(xs, opt, base, color="#52be80", alpha=0.22, label="Économie shadow")

        ax.set_title(
            f"{summary.label}\nÉconomie : {summary.saved_pct:.2f}% "
            f"(${summary.total_saved_usd:.4f})",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Requêtes réussies (cumul)")
        ax.set_ylabel("Coût shadow cumulé (USD)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_latency_chart(
    output_path: Path,
    *,
    summary: BenchmarkSummary,
) -> None:
    routes = ("cache", "simple", "complex")
    labels: list[str] = []
    ov_vals: list[float] = []
    llm_vals: list[float] = []

    for route in routes:
        stats = summary.per_route_latency[route]
        labels.append(f"{route}\nP50 (n={stats.count})")
        ov_vals.append(stats.overhead_p50_ms)
        llm_vals.append(stats.llm_p50_ms)
        labels.append(f"{route}\nP95 (n={stats.count})")
        ov_vals.append(stats.overhead_p95_ms)
        llm_vals.append(stats.llm_p95_ms)

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    xs = list(range(len(labels)))
    ax.bar(xs, ov_vals, color="#2874a6", label="Router overhead (cache + N0/N1)")
    ax.bar(xs, llm_vals, bottom=ov_vals, color="#d68910", label="Latence LLM upstream")

    for x, ov, llm in zip(xs, ov_vals, llm_vals, strict=True):
        total = ov + llm
        if total > 0:
            ax.text(
                x,
                total + max(total * 0.02, 2.0),
                f"{total:.0f} ms",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Latence (ms)")
    ax.set_title(
        f"Décomposition de latence P50/P95 — {summary.label}",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _format_summary_table(summary: BenchmarkSummary) -> str:
    rows = [
        (
            "Requêtes traitées (OK / erreurs / 429)",
            f"{summary.ok_rows} / {summary.error_rows} / {summary.rate_limited_rows}",
        ),
        (
            "Répartition cache / simple / complex",
            f"{summary.cache_hits} / {summary.simple_count} / {summary.complex_count}",
        ),
        ("Cache hit rate global", f"{summary.overall_cache_hit_rate_pct:.2f} %"),
        (
            "Cache hit rate (paraphrases vraies)",
            f"{summary.paraphrase_cache_hits}/{summary.paraphrase_total} "
            f"({summary.paraphrase_hit_rate_pct:.2f} %)",
        ),
        (
            "Taux de faux positifs cache (pièges)",
            f"{summary.trap_cache_hits}/{summary.trap_total} ({summary.cache_fp_rate_pct:.2f} %)",
        ),
        (
            "Précision du routeur (hors paraphrases)",
            f"{summary.router_correct}/{summary.router_eval_total} "
            f"({summary.router_accuracy_pct:.2f} %)",
        ),
        (
            "Coût réel facturé (mode :free)",
            f"${summary.total_real_cost_usd:.6f}"
            if summary.total_real_cost_usd is not None
            else "N/A (projection)",
        ),
        (
            "Coût shadow Baseline (100% complexe)",
            f"${summary.total_baseline_shadow_cost_usd:.6f}",
        ),
        ("Coût shadow Optimisé", f"${summary.total_shadow_cost_usd:.6f}"),
        (
            "Économie shadow",
            f"${summary.total_saved_usd:.6f} ({summary.saved_pct:.2f} %)",
        ),
        (
            "Router overhead P50 / P95",
            f"{summary.router_overhead_p50_ms:.2f} ms / {summary.router_overhead_p95_ms:.2f} ms",
        ),
        (
            "Latence LLM (hors cache) P50 / P95",
            f"{summary.llm_latency_p50_ms:.2f} ms / {summary.llm_latency_p95_ms:.2f} ms",
        ),
        (
            "Latence totale P50 / P95",
            f"{summary.total_p50_ms:.2f} ms / {summary.total_p95_ms:.2f} ms",
        ),
        ("Fallbacks déclenchés", str(summary.fallback_count)),
        ("Requêtes à tokens estimés", str(summary.estimated_token_rows)),
    ]
    if summary.fact_recall_overall_pct is not None:
        rows.append(
            (
                "Rappel lexical `expected_facts` (global)",
                f"{summary.fact_recall_overall_pct:.2f} % "
                f"({summary.fact_all_matched_count}/{summary.ok_rows} complets)",
            )
        )
    if summary.fact_recall_simple_pct is not None:
        rows.append(("Rappel `expected_facts` (simple)", f"{summary.fact_recall_simple_pct:.2f} %"))
    if summary.fact_recall_complex_pct is not None:
        rows.append(
            ("Rappel `expected_facts` (complex)", f"{summary.fact_recall_complex_pct:.2f} %")
        )

    lines = ["| Métrique | Valeur |", "| :--- | :--- |"]
    for key, val in rows:
        lines.append(f"| {key} | {val} |")
    return "\n".join(lines)


def _format_audit_sample(live_records: list[LiveRecord] | None) -> str:
    if not live_records:
        return "_Aucun échantillon live disponible pour la revue manuelle._"
    ok = [r for r in live_records if r.status == "ok"]
    simples = [r for r in ok if r.expected_tier == "simple" and r.route_taken != "cache"][:3]
    complexes = [r for r in ok if r.expected_tier == "complex"][:3]
    sample = simples + complexes
    if not sample:
        return "_Aucune réponse LLM réussie à auditer._"

    lines = [
        "| ID | Route | Modèle | Faits (`ok/total`) | Manquants | Extrait réponse |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in sample:
        excerpt = re.sub(r"\s+", " ", r.answer).strip()[:100].replace("|", "\\|")
        missing = ", ".join(r.missing_facts) if r.missing_facts else "—"
        lines.append(
            f"| `{r.row_id}` | `{r.route_taken}` | `{r.model_used or '-'}` | "
            f"{r.facts_matched}/{r.facts_total} | {missing} | {excerpt} |"
        )
    return "\n".join(lines)


def render_results_markdown(
    *,
    registry: ModelRegistry,
    live_summary: BenchmarkSummary | None,
    live_records: list[LiveRecord] | None,
    sim_summary: BenchmarkSummary | None,
    health_meta: dict[str, Any] | None = None,
) -> str:
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    simple_p = registry.get_tier("simple").shadow_pricing
    complex_p = registry.get_tier("complex").shadow_pricing

    sections: list[str] = [
        "# Benchmark A/B — `routefin-ai`",
        "",
        f"> Généré le **{generated_at}** | Registre : `{registry.registry_version}` "
        f"(mis à jour le `{registry.updated_at}`)",
    ]
    if health_meta:
        sections.append(
            f"> Configuration API : `provider_mode={health_meta.get('provider_mode')}`, "
            f"`strict_free_only={health_meta.get('strict_free_only')}`, "
            f"`cache_threshold={health_meta.get('cache_threshold')}`"
        )

    sections.extend(["", "## 1. Grille Shadow Pricing (`config/models.yaml`)", ""])
    sections.append(
        "| Tier | Modèle commercial de référence | Input ($/1M) | Output ($/1M) | Vérifié le |"
    )
    sections.append("| :--- | :--- | :--- | :--- | :--- |")
    sections.append(
        f"| `simple` | `{simple_p.reference_model}` | ${simple_p.input_usd_per_1m} | "
        f"${simple_p.output_usd_per_1m} | `{simple_p.verified_at}` |"
    )
    sections.append(
        f"| `complex` (baseline) | `{complex_p.reference_model}` | "
        f"${complex_p.input_usd_per_1m} | ${complex_p.output_usd_per_1m} | "
        f"`{complex_p.verified_at}` |"
    )

    sections.extend(["", "## 2. Résultats live mesurés (`golden_live_45.jsonl`)", ""])
    if live_summary is not None:
        if live_summary.data_source == "mock_dry_run":
            sections.append(
                "> **AVERTISSEMENT :** Ce run a été exécuté en mode `mock` (dry-run). "
                "Ne pas publier ces chiffres comme benchmark OpenRouter live."
            )
            sections.append("")
        sections.append(_format_summary_table(live_summary))
        if live_summary.notes:
            sections.extend(["", *[f"* {n}" for n in live_summary.notes]])
    else:
        sections.append("_Non exécuté dans ce run (`--mode simulate` autonome)._")

    sim_heading = (
        "## 3. Projection simulée · 50/25/15/10"
        if sim_summary is None
        else (
            f"## 3. {sim_summary.label} · 50/25/15/10"
            if sim_summary.label.startswith("Projection simulée")
            else f"## 3. Projection simulée — {sim_summary.label} · 50/25/15/10"
        )
    )
    sections.extend(["", sim_heading, ""])
    if sim_summary is not None:
        if sim_summary.data_source == "synthetic_demo":
            sections.append(
                f"> **AVERTISSEMENT — {sim_summary.label} :** Projection basée sur des "
                "paramètres synthétiques / mock, et **non** sur des mesures OpenRouter live."
            )
            sections.append("")
        sections.append(_format_summary_table(sim_summary))
        if sim_summary.notes:
            sections.extend(["", *[f"* {n}" for n in sim_summary.notes]])
    else:
        sections.append(
            "_Projection non générée. Exécuter `--mode simulate --from-live "
            "benchmarks/raw_live_45.jsonl --n 1000`._"
        )

    sections.extend(
        [
            "",
            "## 4. Visualisations",
            "",
            "![Coût shadow cumulé Baseline vs Optimisé](chart_cumulative_cost.png)",
            "",
            "![Décomposition latence P50/P95 par route](chart_latency_breakdown.png)",
            "",
            "## 5. Audit qualitatif (échantillon `Simple` vs `Complexe`)",
            "",
            _format_audit_sample(live_records),
            "",
            "## 6. Méthodologie & Limites assumées",
            "",
            "* **Conservatisme baseline :** pour les requêtes `simple`, la baseline "
            "réemploie le même volume de tokens facturé au tarif `complex` (un modèle "
            "complexe générant souvent plus de tokens, l'économie réelle peut varier).",
            "* **Exécution `:free` vs Shadow Pricing :** le coût réel facturé sur "
            "OpenRouter `:free` est de `$0.00` ; les économies affichées projettent "
            "les tokens réellement mesurés aux tarifs API commerciaux cités ci-dessus.",
            "* **Proxys qualitatifs :** le rappel lexical sur `expected_facts` vérifie "
            "la présence factuelle des montants/délais/stocks, mais ne remplace pas une "
            "relecture humaine du raisonnement et du ton sur les litiges complexes.",
            "* **Sources tarifaires :** "
            f"[simple]({simple_p.source_url}) · [complex]({complex_p.source_url}).",
            "",
        ]
    )
    return "\n".join(sections)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark A/B routefin-ai [CARD-13].")
    parser.add_argument(
        "--mode",
        choices=("live", "simulate"),
        required=True,
        help="live: appelle l'API sur golden_live_45 ; simulate: projette N requêtes.",
    )
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_LIVE_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--raw-output", type=Path, default=None)
    parser.add_argument("--from-live", type=Path, default=None)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tenant-id", default="bench_live")
    parser.add_argument("--min-interval-sec", type=float, default=3.5)
    parser.add_argument("--timeout-sec", type=float, default=90.0)
    parser.add_argument("--admin-key", default=None)
    parser.add_argument("--allow-mock", action="store_true")
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-clear-cache", action="store_true")
    parser.add_argument("--no-check-key", action="store_true")
    return parser.parse_args()


async def main_async(args: argparse.Namespace) -> int:
    settings = get_settings()
    registry = load_model_registry(settings.models_config_path)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path: Path = args.raw_output or (out_dir / "raw_live_45.jsonl")

    live_records: list[LiveRecord] | None = None
    live_summary: BenchmarkSummary | None = None
    sim_summary: BenchmarkSummary | None = None
    health_meta: dict[str, Any] | None = None

    if args.mode == "live":
        admin_key = args.admin_key
        if admin_key is None and settings.has_valid_key(settings.admin_api_key):
            admin_key = settings.admin_api_key.get_secret_value()  # type: ignore[union-attr]

        live_records, health_meta = await run_live_campaign(
            dataset_path=args.dataset,
            api_url=args.api_url,
            raw_output_path=raw_path,
            tenant_id=args.tenant_id,
            min_interval_sec=args.min_interval_sec,
            admin_key=admin_key,
            allow_mock=args.allow_mock,
            resume=args.resume,
            clear_cache=not args.no_clear_cache,
            timeout_sec=args.timeout_sec,
            check_key=not args.no_check_key,
        )
        p_mode = str(health_meta.get("provider_mode", "live"))
        src_kind: DataSourceKind = "live" if p_mode == "live" else "mock_dry_run"
        label = (
            "Run live mesuré (golden_live_45)"
            if src_kind == "live"
            else "Dry-run MOCK (golden_live_45)"
        )
        live_summary = summarize_records(
            live_records,
            label=label,
            data_source=src_kind,
            notes=[f"Sauvegarde brute : `{raw_path.name}`."],
        )
    else:
        if args.from_live is not None:
            live_records = load_live_records(args.from_live)
            has_mock = any(r.provider_mode == "mock" for r in live_records)
            src_kind = "mock_dry_run" if has_mock else "live"
            live_summary = summarize_records(
                live_records,
                label=("Dry-run MOCK (source)" if has_mock else "Run live mesuré (golden_live_45)"),
                data_source=src_kind,
                notes=[f"Chargé depuis `{args.from_live.name}`."],
            )
        sim_summary = simulate_projection(
            n=args.n,
            seed=args.seed,
            registry=registry,
            from_live_records=live_records,
            allow_synthetic=args.allow_synthetic,
        )

    chart_cost = out_dir / "chart_cumulative_cost.png"
    chart_lat = out_dir / "chart_latency_breakdown.png"
    generate_cost_chart(
        chart_cost,
        live_summary=live_summary,
        sim_summary=sim_summary,
    )
    lat_source = live_summary if live_summary is not None else sim_summary
    if lat_source is not None:
        generate_latency_chart(chart_lat, summary=lat_source)

    results_md = render_results_markdown(
        registry=registry,
        live_summary=live_summary,
        live_records=live_records,
        sim_summary=sim_summary,
        health_meta=health_meta,
    )
    results_path = out_dir / "RESULTS.md"
    results_path.write_text(results_md, encoding="utf-8")

    print(f"\nRapport écrit : {results_path}")
    print(f"Graphiques    : {chart_cost.name}, {chart_lat.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
