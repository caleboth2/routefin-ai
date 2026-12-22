import json

from pydantic import BaseModel

from app.providers.base import ChatMessage, LLMResult, estimate_tokens


class MockProvider:
    """Provider déterministe pour la CI et les tests sans quota API."""

    def __init__(
        self,
        *,
        provider_name: str = "mock",
        canned_text: str | None = None,
        canned_json: dict | None = None,
        actual_model_override: str | None = None,
        latency_ms: float = 12.5,
    ) -> None:
        self.provider_name = provider_name
        self._canned_text = canned_text
        self._canned_json = canned_json
        self._actual_model_override = actual_model_override
        self._latency_ms = latency_ms
        self.calls: list[dict] = []

    async def generate(
        self,
        *,
        messages: list[ChatMessage],
        model_id: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_schema: type[BaseModel] | None = None,
        fallback_models: list[str] | None = None,
    ) -> LLMResult:
        self.calls.append(
            {
                "messages": messages,
                "model_id": model_id,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_schema": response_schema,
                "fallback_models": fallback_models,
            }
        )
        if response_schema is not None:
            payload = self._canned_json or {
                "tier": "simple",
                "confidence": 0.95,
                "reason": "Requête mock déterministe",
            }
            content = json.dumps(payload, ensure_ascii=False)
        else:
            last_user = messages[-1].content
            content = self._canned_text or (
                f"[MOCK:{model_id}] Réponse simulée pour : {last_user[:80]}"
            )

        prompt_text = " ".join(m.content for m in messages)
        return LLMResult(
            content=content,
            provider=self.provider_name,
            requested_model=model_id,
            actual_model=self._actual_model_override or model_id,
            prompt_tokens=estimate_tokens(prompt_text),
            completion_tokens=estimate_tokens(content),
            reasoning_tokens=0,
            tokens_estimated=False,
            latency_ms=self._latency_ms,
            finish_reason="stop",
        )

    async def aclose(self) -> None:
        return None
