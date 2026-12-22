from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PLACEHOLDER_MARKERS = ("replace-me", "changeme", "your-", "todo")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    app_env: Literal["dev", "test", "prod"] = "dev"
    provider_mode: Literal["mock", "live"] = "live"
    log_format: Literal["auto", "console", "json"] = "auto"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Clés API multi-providers (masquées dans les logs via SecretStr)
    openrouter_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    zai_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    admin_api_key: SecretStr | None = None

    # Infrastructure & cache sémantique
    redis_url: str = "redis://redis:6379/0"
    fastembed_cache_path: Path = Path(".fastembed_cache")
    cache_distance_threshold: float = Field(default=0.10, gt=0.0, lt=1.0)
    cache_ttl_seconds: int = Field(default=3600, gt=0, le=604_800)
    cache_default_tenant: str = Field(
        default="shop_fr_demo",
        pattern=r"^[a-z0-9_-]{3,40}$",
    )

    # Limites & timeouts (protection contre le throttling :free)
    rate_limit_min_interval_sec: float = Field(default=3.5, ge=0.0, le=60.0)
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)
    router_classifier_timeout_seconds: float = Field(default=2.0, gt=0.0, le=10.0)

    # Chemins locaux
    models_config_path: Path = Path("config/models.yaml")
    catalog_path: Path = Path("data/catalog_fr.json")
    ledger_db_path: Path = Path("data/ledger.db")

    @field_validator("redis_url")
    @classmethod
    def validate_redis_url(cls, value: str) -> str:
        if not value.startswith(("redis://", "rediss://")):
            raise ValueError("REDIS_URL doit commencer par redis:// ou rediss://")
        return value

    def has_valid_key(self, secret: SecretStr | None) -> bool:
        if secret is None:
            return False
        raw = secret.get_secret_value().strip().lower()
        return bool(raw) and not any(marker in raw for marker in PLACEHOLDER_MARKERS)

    @model_validator(mode="after")
    def validate_live_credentials(self) -> "Settings":
        if self.provider_mode == "live":
            keys = (
                self.openrouter_api_key,
                self.groq_api_key,
                self.zai_api_key,
                self.openai_api_key,
                self.gemini_api_key,
            )
            if not any(self.has_valid_key(k) for k in keys):
                raise ValueError(
                    "PROVIDER_MODE=live exige au moins une clé API réelle "
                    "(non vide et sans placeholder)."
                )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
