import io
import json
import logging
from pathlib import Path

import httpx
import pytest
import structlog

from app.api.dependencies import (
    AppContainer,
    build_catalog_system_prompt,
    load_catalog,
)
from app.api.main import create_app
from app.api.middleware import resolve_request_id
from app.api.orchestrator import RoutePipelineService
from app.cache.entities import load_catalog_brands
from app.cache.semantic_cache import EcommerceSemanticCache
from app.core.config import Settings
from app.core.logging import (
    configure_logging,
    get_logger,
    redact_sensitive_data,
    resolve_json_mode,
)
from app.finops.ledger import FinOpsLedger
from app.finops.registry import load_model_registry
from app.providers.mock import MockProvider
from app.router.hybrid_router import HybridComplexityRouter

REQUIRED_ROUTE_LOG_KEYS = {
    "event",
    "timestamp",
    "level",
    "request_id",
    "route_taken",
    "classifier_source",
    "cache_distance",
    "requested_model",
    "actual_model",
    "fallback_triggered",
    "error_origin",
    "router_overhead_ms",
    "llm_latency_ms",
    "shadow_cost_usd",
}


class _NoopCacheBackend:
    async def acheck(self, **kwargs) -> list[dict]:
        return []

    async def astore(self, **kwargs) -> str:
        return "noop"

    async def aclear(self) -> None:
        return None

    async def adrop(self) -> None:
        return None

    async def adisconnect(self) -> None:
        return None


class _HealthyRedis:
    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


@pytest.mark.parametrize(
    ("log_format", "app_env", "expected"),
    [
        ("auto", "dev", False),
        ("auto", "test", False),
        ("auto", "prod", True),
        ("json", "dev", True),
        ("console", "prod", False),
    ],
)
def test_resolve_json_mode(log_format: str, app_env: str, expected: bool) -> None:
    assert (
        resolve_json_mode(
            log_format=log_format,  # type: ignore[arg-type]
            app_env=app_env,
        )
        is expected
    )


def test_redact_sensitive_data_masks_secrets_but_keeps_token_metrics() -> None:
    event = {
        "event": (
            "debug sk-or-v1-secret123456789 and Bearer mysecrettoken99 contact client@example.com"
        ),
        "openrouter_api_key": "sk-or-v1-abcdef123456",
        "headers": {"Authorization": "Bearer abcdefgh1234", "X-Admin-Key": "s3cr3t"},
        "nested": [{"query": "Ma commande CMD-12345", "groq_key_hint": "gsk_1234567890abcd"}],
        "tokens_in": 120,
        "tokens_out": 45,
        "reasoning_tokens": 12,
        "shadow_cost_usd": 0.001234,
        "route_taken": "simple",
    }
    cleaned = redact_sensitive_data(None, "info", dict(event))  # type: ignore[arg-type]

    assert "sk-or-v1-secret123456789" not in cleaned["event"]
    assert "mysecrettoken99" not in cleaned["event"]
    assert "client@example.com" not in cleaned["event"]
    assert cleaned["openrouter_api_key"] == "[REDACTED]"
    assert cleaned["headers"]["Authorization"] == "[REDACTED]"
    assert cleaned["headers"]["X-Admin-Key"] == "[REDACTED]"
    assert cleaned["nested"][0]["query"] == "[REDACTED]"
    assert "gsk_1234567890abcd" not in cleaned["nested"][0]["groq_key_hint"]
    assert cleaned["tokens_in"] == 120
    assert cleaned["tokens_out"] == 45
    assert cleaned["reasoning_tokens"] == 12
    assert cleaned["shadow_cost_usd"] == 0.001234
    assert cleaned["route_taken"] == "simple"


@pytest.mark.parametrize(
    ("raw_id", "should_preserve"),
    [
        ("trace-abc_123.45", True),
        ("bad id\r\ninjected", False),
        ("x", False),
        (None, False),
    ],
)
def test_resolve_request_id_sanitization(
    raw_id: str | None,
    should_preserve: bool,
) -> None:
    resolved = resolve_request_id(raw_id)
    if should_preserve:
        assert resolved == raw_id
    else:
        assert resolved.startswith("req-")


def test_json_formatter_handles_structlog_and_stdlib_with_contextvars() -> None:
    buf = io.StringIO()
    configure_logging(log_format="json", app_env="dev", log_level="INFO", stream=buf)
    try:
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id="req-ctx001")
        get_logger("test.struct").info("event_one", shadow_cost_usd=0.001)
        logging.getLogger("test.std").warning("std err key=sk-or-v1-leaked9999")
    finally:
        structlog.contextvars.clear_contextvars()
        configure_logging(log_format="console", app_env="test", log_level="WARNING")

    lines = [line for line in buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2

    first = json.loads(lines[0])
    second = json.loads(lines[1])
    assert first["request_id"] == "req-ctx001"
    assert first["event"] == "event_one"
    assert second["request_id"] == "req-ctx001"
    assert "sk-or-v1-leaked9999" not in second["event"]


async def test_route_request_emits_single_json_event_and_echoes_header(
    tmp_path: Path,
) -> None:
    buf = io.StringIO()
    configure_logging(log_format="json", app_env="dev", log_level="INFO", stream=buf)

    settings = Settings(
        _env_file=None,
        app_env="dev",
        provider_mode="mock",
        ledger_db_path=tmp_path / "ledger.db",
    )
    registry = load_model_registry(Path("config/models.yaml"))
    catalog = load_catalog(Path("data/catalog_fr.json"))
    ledger = FinOpsLedger(settings.ledger_db_path)
    cache = EcommerceSemanticCache(
        backend=_NoopCacheBackend(),  # type: ignore[arg-type]
        known_brands=load_catalog_brands(Path("data/catalog_fr.json")),
    )
    provider = MockProvider(provider_name="openrouter")
    router = HybridComplexityRouter(
        classifier_provider=provider,
        classifier_model_id=registry.get_tier("simple").primary.model_id,
        known_brands=load_catalog_brands(Path("data/catalog_fr.json")),
    )
    pipeline = RoutePipelineService(
        registry=registry,
        cache=cache,
        router=router,
        providers={"openrouter": provider},
        ledger=ledger,
        catalog_system_prompt=build_catalog_system_prompt(catalog),
        catalog_version=catalog.catalog_version,
    )
    container = AppContainer(
        settings=settings,
        registry=registry,
        catalog=catalog,
        ledger=ledger,
        cache=cache,
        pipeline=pipeline,
        providers={"openrouter": provider},
        redis_client=_HealthyRedis(),
    )
    app = create_app(injected_container=container)

    secret_query = "Quel est le prix du PHN-101 ? client@example.com"
    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                res = await client.post(
                    "/v1/chat/route",
                    json={"query": secret_query},
                    headers={"X-Request-ID": "trace-demo-001"},
                )
    finally:
        configure_logging(log_format="console", app_env="test", log_level="WARNING")

    assert res.status_code == 200
    assert res.headers["x-request-id"] == "trace-demo-001"
    assert res.json()["request_id"] == "trace-demo-001"

    lines = [line for line in buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1, f"Attendu 1 ligne JSON, reçu {len(lines)} : {lines}"

    event = json.loads(lines[0])
    assert REQUIRED_ROUTE_LOG_KEYS.issubset(event.keys())
    assert event["event"] == "route_request_completed"
    assert event["request_id"] == "trace-demo-001"
    assert event["route_taken"] == "simple"
    assert event["classifier_source"] == "heuristic_n0"
    assert event["fallback_triggered"] is False
    assert event["error_origin"] is None
    assert "PHN-101" not in lines[0]
    assert "client@example.com" not in lines[0]
    assert event["query_sha256"]
    assert structlog.contextvars.get_contextvars() == {}
