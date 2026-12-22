import re
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FREE_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*:free\Z")
ProviderName = Literal["openrouter", "groq", "zai", "openai", "gemini"]
TierName = Literal["simple", "complex"]


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderName
    model_id: str = Field(min_length=3, max_length=120)
    is_free_tier: bool = False
    supports_structured_outputs: bool = True
    notes: str | None = Field(default=None, max_length=240)

    @model_validator(mode="after")
    def enforce_strict_free_suffix(self) -> "ModelSpec":
        if self.model_id.startswith("~"):
            raise ValueError(
                f"Alias flottant interdit ({self.model_id}) : épinglez un ID de modèle explicite."
            )
        if self.model_id == "openrouter/free":
            raise ValueError(
                "Le méta-routeur aléatoire openrouter/free est interdit "
                "car il casse la reproductibilité du routage."
            )
        if self.is_free_tier and self.provider == "openrouter":
            if not FREE_MODEL_ID_RE.fullmatch(self.model_id):
                raise ValueError(
                    f"ID OpenRouter :free invalide ({self.model_id}). "
                    "Doit correspondre exactement à <org>/<model>:free "
                    "sans espace ni caractère parasite."
                )
        elif self.model_id.endswith(":free") and not self.is_free_tier:
            raise ValueError(
                f"Incohérence : {self.model_id} se termine par :free mais is_free_tier=False."
            )
        return self


class ShadowPricing(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    reference_model: str = Field(min_length=3, max_length=120)
    input_usd_per_1m: Decimal = Field(gt=Decimal("0"))
    output_usd_per_1m: Decimal = Field(gt=Decimal("0"))
    source_url: str = Field(min_length=8, max_length=300)
    verified_at: date

    @field_validator("source_url")
    @classmethod
    def validate_https_url(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError("source_url doit utiliser https://")
        return value


class TierConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    primary: ModelSpec
    fallbacks: list[ModelSpec] = Field(default_factory=list, max_length=3)
    shadow_pricing: ShadowPricing
    max_tokens_default: int = Field(default=512, ge=64, le=4096)

    @model_validator(mode="after")
    def validate_unique_chain(self) -> "TierConfig":
        seen = {(self.primary.provider, self.primary.model_id)}
        for fb in self.fallbacks:
            key = (fb.provider, fb.model_id)
            if key in seen:
                raise ValueError(f"Doublon détecté dans la chaîne de fallback : {key}")
            seen.add(key)
        return self

    def openrouter_models_chain(self, limit: int = 3) -> list[str]:
        chain = [self.primary, *self.fallbacks]
        return [spec.model_id for spec in chain if spec.provider == "openrouter"][:limit]


class ModelRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    registry_version: str = Field(min_length=3, max_length=40)
    updated_at: date
    strict_free_only: bool = True
    baseline_tier: TierName = "complex"
    tiers: dict[TierName, TierConfig]

    @model_validator(mode="after")
    def validate_registry_policies(self) -> "ModelRegistry":
        missing = {"simple", "complex"} - set(self.tiers.keys())
        if missing:
            raise ValueError(f"Tiers manquants dans models.yaml : {missing}")
        if self.strict_free_only:
            for tier_name, tier in self.tiers.items():
                chain = [tier.primary, *tier.fallbacks]
                for spec in chain:
                    if not spec.is_free_tier:
                        raise ValueError(
                            f"strict_free_only=True mais {spec.model_id} "
                            f"(tier={tier_name}) n'est pas marqué gratuit."
                        )
        return self

    def get_tier(self, tier: TierName) -> TierConfig:
        return self.tiers[tier]

    def iter_chain(self, tier: TierName) -> list[ModelSpec]:
        cfg = self.tiers[tier]
        return [cfg.primary, *cfg.fallbacks]


def load_model_registry(path: Path | str) -> ModelRegistry:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Fichier de registre introuvable : {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("models.yaml doit contenir un objet YAML racine.")
    return ModelRegistry.model_validate(raw)


@lru_cache
def get_model_registry(path: str = "config/models.yaml") -> ModelRegistry:
    return load_model_registry(path)
