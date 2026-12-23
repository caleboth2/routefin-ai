from pathlib import Path

import pytest
from pydantic import ValidationError

from app.finops.registry import (
    ModelRegistry,
    ModelSpec,
    ShadowPricing,
    load_model_registry,
)


def test_real_models_yaml_loads_and_enforces_free_only() -> None:
    registry = load_model_registry(Path("config/models.yaml"))
    assert registry.strict_free_only is True
    assert registry.baseline_tier == "complex"

    for tier_name in ("simple", "complex"):
        chain = registry.iter_chain(tier_name)
        assert len(chain) >= 2
        assert len(registry.get_tier(tier_name).fallbacks) <= 3
        assert len(registry.get_tier(tier_name).openrouter_models_chain()) <= 3
        for spec in chain:
            assert spec.is_free_tier is True
            if spec.provider == "openrouter":
                assert spec.model_id.endswith(":free")


@pytest.mark.parametrize(
    "bad_id",
    [
        "prime-intellect/intellect-4",
        "prime-intellect/intellect-4:free ",
        "prime-intellect/intellect-4:free:nitro",
        "~recursive/flint-latest:free",
        "openrouter/free",
        "intellect-4:free",
        "nvidia/nemotron-3.5-super-vl:free\n",
    ],
)
def test_model_spec_rejects_unsafe_or_floating_free_ids(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        ModelSpec(provider="openrouter", model_id=bad_id, is_free_tier=True)


def test_model_spec_rejects_free_suffix_when_flag_is_false() -> None:
    with pytest.raises(ValidationError, match="Incohérence"):
        ModelSpec(
            provider="openrouter",
            model_id="liquid/lfm-3-1.7b:free",
            is_free_tier=False,
        )


def test_registry_rejects_paid_fallback_when_strict_free_enabled() -> None:
    pricing = {
        "reference_model": "google/gemini-3.5-flash-lite",
        "input_usd_per_1m": "0.30",
        "output_usd_per_1m": "2.50",
        "source_url": "https://benchlm.ai/google/api-pricing",
        "verified_at": "2026-12-22",
    }
    raw = {
        "registry_version": "test-v1",
        "updated_at": "2026-12-22",
        "strict_free_only": True,
        "baseline_tier": "complex",
        "tiers": {
            "simple": {
                "primary": {
                    "provider": "openrouter",
                    "model_id": "liquid/lfm-3-1.7b:free",
                    "is_free_tier": True,
                },
                "fallbacks": [
                    {
                        "provider": "openai",
                        "model_id": "gpt-6-luna",
                        "is_free_tier": False,
                    }
                ],
                "shadow_pricing": pricing,
            },
            "complex": {
                "primary": {
                    "provider": "openrouter",
                    "model_id": "prime-intellect/intellect-4:free",
                    "is_free_tier": True,
                },
                "fallbacks": [],
                "shadow_pricing": pricing,
            },
        },
    }
    with pytest.raises(ValidationError, match="strict_free_only=True"):
        ModelRegistry.model_validate(raw)


def test_registry_rejects_more_than_three_fallbacks() -> None:
    pricing = ShadowPricing(
        reference_model="google/gemini-3.5-flash-lite",
        input_usd_per_1m="0.30",
        output_usd_per_1m="2.50",
        source_url="https://benchlm.ai/google/api-pricing",
        verified_at="2026-12-22",
    ).model_dump()
    raw = {
        "registry_version": "test-v1",
        "updated_at": "2026-12-22",
        "strict_free_only": True,
        "tiers": {
            "simple": {
                "primary": {
                    "provider": "openrouter",
                    "model_id": "liquid/lfm-3-1.7b:free",
                    "is_free_tier": True,
                },
                "fallbacks": [
                    {
                        "provider": "openrouter",
                        "model_id": f"org/model-{i}:free",
                        "is_free_tier": True,
                    }
                    for i in range(4)
                ],
                "shadow_pricing": pricing,
            },
            "complex": {
                "primary": {
                    "provider": "openrouter",
                    "model_id": "prime-intellect/intellect-4:free",
                    "is_free_tier": True,
                },
                "fallbacks": [],
                "shadow_pricing": pricing,
            },
        },
    }
    with pytest.raises(ValidationError):
        ModelRegistry.model_validate(raw)
