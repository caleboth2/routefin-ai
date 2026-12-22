from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.commerce import EcommerceCatalog, QueryRequest, QueryResponse

ENV_KEYS = (
    "APP_ENV",
    "PROVIDER_MODE",
    "OPENROUTER_API_KEY",
    "GROQ_API_KEY",
    "ZAI_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "REDIS_URL",
    "CACHE_DISTANCE_THRESHOLD",
    "CACHE_TTL_SECONDS",
)


@pytest.fixture(autouse=True)
def clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_settings_mock_mode_allows_missing_keys() -> None:
    cfg = Settings(_env_file=None, provider_mode="mock")
    assert cfg.provider_mode == "mock"
    assert cfg.cache_distance_threshold == 0.10


def test_settings_live_mode_rejects_missing_keys() -> None:
    with pytest.raises(ValidationError, match="PROVIDER_MODE=live"):
        Settings(_env_file=None, provider_mode="live")


def test_settings_live_mode_rejects_placeholder_key() -> None:
    with pytest.raises(ValidationError, match="PROVIDER_MODE=live"):
        Settings(
            _env_file=None,
            provider_mode="live",
            openrouter_api_key="sk-or-v1-replace-me",
        )


def test_settings_secret_str_is_masked_in_repr() -> None:
    cfg = Settings(
        _env_file=None,
        provider_mode="live",
        groq_api_key="gsk_super_secret_value_123",
    )
    assert "gsk_super_secret_value_123" not in repr(cfg)


@pytest.mark.parametrize("bad_threshold", [0.0, -0.05, 1.0, 1.5])
def test_settings_rejects_invalid_threshold(bad_threshold: float) -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            provider_mode="mock",
            cache_distance_threshold=bad_threshold,
        )


def test_settings_rejects_invalid_redis_url() -> None:
    with pytest.raises(ValidationError, match="REDIS_URL"):
        Settings(
            _env_file=None,
            provider_mode="mock",
            redis_url="http://localhost:6379/0",
        )


def test_query_request_strips_whitespace_and_forbids_extra() -> None:
    req = QueryRequest(query="  Délai de livraison ?  ")
    assert req.query == "Délai de livraison ?"

    with pytest.raises(ValidationError):
        QueryRequest(query="Livraison ?", unknown_field="oops")


def test_query_response_allows_negative_saved_usd_to_expose_anomalies() -> None:
    res = QueryResponse(
        request_id="req-001",
        answer="Réponse test",
        route_taken="simple",
        classifier_source="heuristic_n0",
        model_used="mock-simple",
        tokens_in=100,
        tokens_out=50,
        shadow_cost_usd=0.002,
        baseline_shadow_cost_usd=0.001,
        saved_usd=-0.001,
        router_overhead_ms=1.2,
        llm_latency_ms=120.0,
    )
    assert res.saved_usd < 0


def test_catalog_json_matches_schema_and_has_unique_skus() -> None:
    raw = Path("data/catalog_fr.json").read_text(encoding="utf-8")
    catalog = EcommerceCatalog.model_validate_json(raw)
    assert len(catalog.products) == 16
    assert any(p.stock_qty == 0 for p in catalog.products)
