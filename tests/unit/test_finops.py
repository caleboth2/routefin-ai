from decimal import Decimal
from pathlib import Path

import pytest

from app.finops.calculator import (
    calculate_request_costs,
    compute_token_cost,
    round_display_usd,
)
from app.finops.ledger import FinOpsLedger, LedgerEvent, percentile
from app.finops.registry import load_model_registry


@pytest.fixture
def registry():
    return load_model_registry(Path("config/models.yaml"))


def test_compute_token_cost_exact_decimal(registry) -> None:
    # google/gemini-3.5-flash-lite: $0.30 / 1M in, $2.50 / 1M out
    simple_pricing = registry.get_tier("simple").shadow_pricing
    cost = compute_token_cost(
        tokens_in=1000,
        tokens_out=500,
        pricing=simple_pricing,
    )
    assert cost == Decimal("0.001550000")

    # Vérifie que 1 token (3e-7 USD) n'est pas tronqué à zéro.
    one_tok = compute_token_cost(
        tokens_in=1,
        tokens_out=0,
        pricing=simple_pricing,
    )
    assert one_tok == Decimal("0.000000300")


def test_calculate_costs_simple_vs_complex_and_cache(registry) -> None:
    simple = calculate_request_costs(
        route_taken="simple",
        registry=registry,
        tokens_in=400,
        tokens_out=200,
        is_free_execution=True,
    )
    # Simple: 400*0.30/1e6 + 200*2.50/1e6 = 0.00012 + 0.00050 = 0.00062
    # Baseline (Sonnet 5.6: $2/$10): 0.00080 + 0.00200 = 0.00280
    assert simple.real_cost_usd == Decimal("0")
    assert simple.shadow_cost_usd == Decimal("0.000620000")
    assert simple.baseline_shadow_cost_usd == Decimal("0.002800000")
    assert simple.saved_usd == Decimal("0.002180000")

    cache_hit = calculate_request_costs(
        route_taken="cache",
        registry=registry,
        avoided_tokens_in=300,
        avoided_tokens_out=150,
    )
    # Baseline évitée: 300*2/1e6 + 150*10/1e6 = 0.00060 + 0.00150 = 0.00210
    assert cache_hit.tokens_in == 0
    assert cache_hit.tokens_out == 0
    assert cache_hit.shadow_cost_usd == Decimal("0")
    assert cache_hit.baseline_shadow_cost_usd == Decimal("0.002100000")
    assert cache_hit.saved_usd == Decimal("0.002100000")


def test_missing_usage_triggers_estimation_flag(registry) -> None:
    res = calculate_request_costs(
        route_taken="complex",
        registry=registry,
        tokens_in=None,
        tokens_out=None,
        prompt_text="Compare l'iPhone 15 et le Galaxy S24",
        response_text="Voici un comparatif détaillé des deux smartphones.",
    )
    assert res.tokens_estimated is True
    assert res.tokens_in > 0
    assert res.tokens_out > 0
    assert res.saved_usd == Decimal("0")


def test_ledger_five_calls_match_manual_calculation_to_6th_decimal(
    tmp_path: Path,
    registry,
) -> None:
    ledger = FinOpsLedger(tmp_path / "ledger.db")

    # 4 requêtes réussies : 1 cache hit, 2 simple, 1 complex
    specs = [
        (
            "req-01",
            "cache",
            "semantic_cache",
            "redis:8",
            0,
            0,
            300,
            150,
            22.0,
            0.0,
            0.04,
            "ok",
        ),
        (
            "req-02",
            "simple",
            "heuristic_n0",
            "liquid/lfm-3-1.7b:free",
            400,
            200,
            0,
            0,
            1.5,
            450.0,
            None,
            "ok",
        ),
        (
            "req-03",
            "simple",
            "llm_n1",
            "nvidia/nemotron-3.5-lightning:free",
            500,
            100,
            0,
            0,
            18.0,
            620.0,
            None,
            "ok",
        ),
        (
            "req-04",
            "complex",
            "heuristic_n0",
            "prime-intellect/intellect-4:free",
            800,
            400,
            0,
            0,
            2.0,
            2100.0,
            None,
            "ok",
        ),
    ]
    for (
        req_id,
        route,
        src,
        model,
        t_in,
        t_out,
        av_in,
        av_out,
        ov_ms,
        llm_ms,
        dist,
        status,
    ) in specs:
        cost = calculate_request_costs(
            route_taken=route,  # type: ignore[arg-type]
            registry=registry,
            tokens_in=None if route == "cache" else t_in,
            tokens_out=None if route == "cache" else t_out,
            avoided_tokens_in=av_in if route == "cache" else None,
            avoided_tokens_out=av_out if route == "cache" else None,
        )
        ledger.record(
            LedgerEvent(
                request_id=req_id,
                route_taken=route,  # type: ignore[arg-type]
                classifier_source=src,
                actual_model=model,
                fallback_triggered=(req_id == "req-03"),
                tokens_in=cost.tokens_in,
                tokens_out=cost.tokens_out,
                real_cost_usd=cost.real_cost_usd,
                shadow_cost_usd=cost.shadow_cost_usd,
                baseline_shadow_cost_usd=cost.baseline_shadow_cost_usd,
                saved_usd=cost.saved_usd,
                router_overhead_ms=ov_ms,
                llm_latency_ms=llm_ms,
                cache_distance=dist,
                status=status,  # type: ignore[arg-type]
            )
        )

    # 5e appel : erreur rate limit (ne doit pas fausser les coûts ni la P95 OK)
    ledger.record(
        LedgerEvent(
            request_id="req-05",
            route_taken="complex",
            classifier_source="heuristic_n0",
            actual_model="prime-intellect/intellect-4:free",
            tokens_in=0,
            tokens_out=0,
            real_cost_usd=Decimal("0"),
            shadow_cost_usd=Decimal("0"),
            baseline_shadow_cost_usd=Decimal("0"),
            saved_usd=Decimal("0"),
            router_overhead_ms=2.0,
            llm_latency_ms=8000.0,
            error_origin="upstream_provider_shared_pool",
            status="rate_limited",
        )
    )

    summary = ledger.summarize()

    # Calcul manuel exact :
    # req-01 (cache, 300/150 évités): shadow=0.000000, baseline=0.002100
    # req-02 (simple, 400/200): shadow=0.000620, baseline=0.002800
    # req-03 (simple, 500/100): shadow=0.000400, baseline=0.002000
    # req-04 (complex, 800/400): shadow=0.005600, baseline=0.005600
    # Totaux : shadow=0.006620, baseline=0.012500, saved=0.005880 (47.04 %)
    assert summary.total_requests == 5
    assert summary.successful_requests == 4
    assert summary.error_requests == 1
    assert summary.cache_hits == 1
    assert summary.simple_requests == 2
    assert summary.complex_requests == 1
    assert summary.fallback_count == 1
    assert summary.cache_hit_rate == 25.0
    assert round_display_usd(summary.total_real_cost_usd) == 0.0
    assert round_display_usd(summary.total_shadow_cost_usd) == 0.006620
    assert round_display_usd(summary.total_baseline_shadow_cost_usd) == 0.012500
    assert round_display_usd(summary.total_saved_usd) == 0.005880
    assert summary.total_saved_pct == 47.04
    # La latence de l'erreur 429 (8000 ms) ne pollue pas la P95 des requêtes OK.
    assert summary.llm_latency_p95_ms < 2200.0


def test_empty_ledger_and_percentile_guard(tmp_path: Path) -> None:
    ledger = FinOpsLedger(tmp_path / "empty.db")
    summary = ledger.summarize()
    assert summary.total_requests == 0
    assert summary.total_saved_pct == 0.0
    assert summary.p95_ms == 0.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 95.0) == 38.5
