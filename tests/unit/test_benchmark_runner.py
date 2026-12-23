import json
from pathlib import Path

import httpx
import pytest

from app.finops.registry import load_model_registry
from benchmarks.run_benchmark import (
    LiveRecord,
    evaluate_expected_facts,
    generate_cost_chart,
    generate_latency_chart,
    render_results_markdown,
    run_live_campaign,
    simulate_projection,
    summarize_records,
)

ROOT = Path(__file__).resolve().parent.parent.parent


def test_evaluate_expected_facts_handles_french_numbers_and_boundaries() -> None:
    answer = (
        "Total optimal : 2\u202f226 € (ou 272.75 EUR après décote de 15%). "
        "Support ouvert dès 09h00 jusqu'à 18h00."
    )
    matched, total, all_ok, missing = evaluate_expected_facts(
        ["2226", "272,75", "15 %", "09:00", "18:00"],
        answer,
    )
    assert matched == 5
    assert total == 5
    assert all_ok is True
    assert missing == []

    # Anti-faux-positif numérique : "0" ne doit pas matcher dans "20" ou "1099".
    m2, _, all_ok2, missing2 = evaluate_expected_facts(
        ["0", "rupture"],
        "Prix 1099 EUR, délai 20 jours.",
    )
    assert m2 == 0
    assert all_ok2 is False
    assert missing2 == ["0", "rupture"]


def test_summarize_records_tracks_fp_rate_and_router_accuracy() -> None:
    records = [
        LiveRecord(
            row_id="S01",
            category="simple",
            expected_tier="simple",
            expected_route="simple",
            query="Délai France ?",
            expected_facts=["2 à 4 jours"],
            timestamp_utc="2026-12-23T05:00:00+00:00",
            http_status=200,
            status="ok",
            provider_mode="live",
            route_taken="simple",
            tokens_in=500,
            tokens_out=50,
            shadow_cost_usd=0.000275,
            baseline_shadow_cost_usd=0.001500,
            saved_usd=0.001225,
            router_overhead_ms=20.0,
            llm_latency_ms=400.0,
            facts_matched=1,
            facts_total=1,
            all_facts_matched=True,
        ),
        LiveRecord(
            row_id="C01",
            category="complex",
            expected_tier="complex",
            expected_route="complex",
            query="Compare A et B",
            expected_facts=["769"],
            timestamp_utc="2026-12-23T05:00:05+00:00",
            http_status=200,
            status="ok",
            provider_mode="live",
            route_taken="complex",
            tokens_in=600,
            tokens_out=200,
            shadow_cost_usd=0.003200,
            baseline_shadow_cost_usd=0.003200,
            saved_usd=0.0,
            router_overhead_ms=25.0,
            llm_latency_ms=1500.0,
            facts_matched=1,
            facts_total=1,
            all_facts_matched=True,
        ),
        LiveRecord(
            row_id="P01",
            category="paraphrase",
            expected_tier="simple",
            expected_route="cache",
            is_paraphrase_of="S01",
            query="Combien de temps France ?",
            expected_facts=["2 à 4 jours"],
            timestamp_utc="2026-12-23T05:00:10+00:00",
            http_status=200,
            status="ok",
            provider_mode="live",
            route_taken="cache",
            shadow_cost_usd=0.0,
            baseline_shadow_cost_usd=0.001500,
            saved_usd=0.001500,
            router_overhead_ms=30.0,
            llm_latency_ms=0.0,
            facts_matched=1,
            facts_total=1,
            all_facts_matched=True,
        ),
        LiveRecord(
            row_id="T01",
            category="semantic_trap",
            expected_tier="simple",
            expected_route="simple",
            must_not_cache_hit_with="S01",
            query="Délai Douala ?",
            expected_facts=["39"],
            timestamp_utc="2026-12-23T05:00:15+00:00",
            http_status=200,
            status="ok",
            provider_mode="live",
            route_taken="simple",
            tokens_in=500,
            tokens_out=50,
            shadow_cost_usd=0.000275,
            baseline_shadow_cost_usd=0.001500,
            saved_usd=0.001225,
            router_overhead_ms=22.0,
            llm_latency_ms=420.0,
            facts_matched=1,
            facts_total=1,
            all_facts_matched=True,
        ),
    ]
    summary = summarize_records(
        records,
        label="Test live",
        data_source="live",
    )
    assert summary.ok_rows == 4
    assert summary.cache_fp_rate_pct == 0.0
    assert summary.paraphrase_hit_rate_pct == 100.0
    assert summary.router_accuracy_pct == 100.0
    assert summary.saved_pct == pytest.approx(51.30, abs=0.01)


def test_simulate_requires_from_live_or_explicit_flag() -> None:
    registry = load_model_registry(ROOT / "config" / "models.yaml")
    with pytest.raises(ValueError, match="--from-live"):
        simulate_projection(
            n=1000,
            seed=42,
            registry=registry,
            from_live_records=None,
            allow_synthetic=False,
        )

    sim_a = simulate_projection(
        n=1000,
        seed=42,
        registry=registry,
        allow_synthetic=True,
    )
    sim_b = simulate_projection(
        n=1000,
        seed=42,
        registry=registry,
        allow_synthetic=True,
    )
    assert sim_a.data_source == "synthetic_demo"
    assert sim_a.total_real_cost_usd is None
    assert sim_a.total_rows == 1000
    assert sim_a.total_shadow_cost_usd == sim_b.total_shadow_cost_usd


def test_charts_and_markdown_report_generation(tmp_path: Path) -> None:
    registry = load_model_registry(ROOT / "config" / "models.yaml")
    sim = simulate_projection(
        n=200,
        seed=7,
        registry=registry,
        allow_synthetic=True,
    )
    cost_png = tmp_path / "chart_cumulative_cost.png"
    lat_png = tmp_path / "chart_latency_breakdown.png"
    generate_cost_chart(cost_png, live_summary=None, sim_summary=sim)
    generate_latency_chart(lat_png, summary=sim)
    assert cost_png.exists() and cost_png.stat().st_size > 1000
    assert lat_png.exists() and lat_png.stat().st_size > 1000

    md = render_results_markdown(
        registry=registry,
        live_summary=None,
        live_records=None,
        sim_summary=sim,
    )
    assert "Projection simulée" in md
    assert "DEMO SYNTHÉTIQUE" in md
    assert str(registry.registry_version) in md
    assert "chart_cumulative_cost.png" in md


async def test_run_live_campaign_aborts_on_mock_unless_allowed(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "mini.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "S01",
                "query": "Délai livraison France ?",
                "category": "simple",
                "expected_tier": "simple",
                "expected_route": "simple",
                "expected_facts": ["2 à 4 jours"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"provider_mode": "mock"})
        if request.url.path == "/v1/cache":
            return httpx.Response(200, json={"status": "cleared"})
        return httpx.Response(
            200,
            json={
                "request_id": "bench-s01",
                "answer": "Délai : 2 à 4 jours ouvrés.",
                "route_taken": "simple",
                "classifier_source": "heuristic_n0",
                "model_used": "mock-simple",
                "fallback_triggered": False,
                "tokens_in": 500,
                "tokens_out": 20,
                "tokens_estimated": False,
                "shadow_cost_usd": 0.0002,
                "baseline_shadow_cost_usd": 0.0012,
                "saved_usd": 0.0010,
                "router_overhead_ms": 12.0,
                "llm_latency_ms": 15.0,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match="PROVIDER_MODE"):
            await run_live_campaign(
                dataset_path=dataset,
                api_url="http://test",
                raw_output_path=tmp_path / "raw.jsonl",
                tenant_id="bench_test",
                min_interval_sec=0.0,
                admin_key=None,
                allow_mock=False,
                resume=False,
                clear_cache=True,
                timeout_sec=10.0,
                check_key=False,
                http_client=client,
            )

        recs, _ = await run_live_campaign(
            dataset_path=dataset,
            api_url="http://test",
            raw_output_path=tmp_path / "raw.jsonl",
            tenant_id="bench_test",
            min_interval_sec=0.0,
            admin_key=None,
            allow_mock=True,
            resume=False,
            clear_cache=True,
            timeout_sec=10.0,
            check_key=False,
            http_client=client,
        )
    assert len(recs) == 1
    assert recs[0].status == "ok"
    assert recs[0].all_facts_matched is True
