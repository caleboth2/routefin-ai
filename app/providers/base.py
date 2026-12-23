import math
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

MessageRole = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: MessageRole
    content: str = Field(min_length=1)


class LLMResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    content: str
    provider: str = Field(min_length=2)
    requested_model: str = Field(min_length=2)
    actual_model: str = Field(min_length=2)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    tokens_estimated: bool = False
    latency_ms: float = Field(ge=0.0)
    finish_reason: str | None = None

    @property
    def fallback_used(self) -> bool:
        return self.actual_model != self.requested_model


class LLMProviderError(RuntimeError):
    """Erreur normalisée multi-providers (prête pour le retry/fallback)."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        error_origin: str | None = None,
        retryable: bool = False,
        limit_source: str | None = None,
        rate_limit_kind: str | None = None,
        rate_limit_remaining: int | None = None,
        rate_limit_reset_ms: int | None = None,
        retry_after_seconds: float | None = None,
        finish_reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.finish_reason = finish_reason
        self.provider = provider
        self.status_code = status_code
        self.error_origin = error_origin
        self.retryable = retryable
        self.limit_source = limit_source
        self.rate_limit_kind = rate_limit_kind
        self.rate_limit_remaining = rate_limit_remaining
        self.rate_limit_reset_ms = rate_limit_reset_ms
        self.retry_after_seconds = retry_after_seconds


def estimate_tokens(text: str) -> int:
    """Estimation prudente (~4 caractères/token) si usage est absent."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


def normalize_strict_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Ajoute additionalProperties=False sur les objets pour mode strict."""
    schema = model_cls.model_json_schema()

    def _walk(node: Any) -> Any:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node.setdefault("additionalProperties", False)
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)
        return node

    return _walk(schema)


@runtime_checkable
class BaseLLMProvider(Protocol):
    provider_name: str

    async def generate(
        self,
        *,
        messages: list[ChatMessage],
        model_id: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_schema: type[BaseModel] | None = None,
        fallback_models: list[str] | None = None,
    ) -> LLMResult: ...

    async def aclose(self) -> None: ...
