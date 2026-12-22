"""Smoke test live (consomme exactement 2 requêtes OpenRouter :free).

Usage:
    uv run python scripts/smoke_providers.py
"""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.finops.registry import load_model_registry  # noqa: E402
from app.providers.base import ChatMessage, LLMProviderError  # noqa: E402
from app.providers.factory import build_provider  # noqa: E402


async def main() -> int:
    settings = get_settings()
    registry = load_model_registry(settings.models_config_path)
    print(f"PROVIDER_MODE = {settings.provider_mode}")

    prompts = {
        "simple": "Quels sont les délais de livraison en France ?",
        "complex": (
            "Compare en 3 puces l'iPhone 15 128 Go (769 EUR) et le "
            "Galaxy S24 256 Go (799 EUR) pour un budget de 800 EUR max."
        ),
    }

    for tier_name in ("simple", "complex"):
        tier = registry.get_tier(tier_name)
        provider = build_provider(tier.primary.provider, settings)
        fallbacks = [fb.model_id for fb in tier.fallbacks if fb.provider == tier.primary.provider]
        try:
            result = await provider.generate(
                messages=[
                    ChatMessage(
                        role="system",
                        content="Assistant e-commerce concis en français.",
                    ),
                    ChatMessage(role="user", content=prompts[tier_name]),
                ],
                model_id=tier.primary.model_id,
                temperature=0.0,
                max_tokens=tier.max_tokens_default,
                fallback_models=fallbacks,
            )
        except LLMProviderError as exc:
            print(
                f"[{tier_name.upper()}][FAIL] status={exc.status_code} "
                f"origin={exc.error_origin} retryable={exc.retryable} msg={exc}"
            )
            return 1
        finally:
            await provider.aclose()

        print(f"\n[{tier_name.upper()}][OK]")
        print(f"  requested_model  : {result.requested_model}")
        print(f"  actual_model     : {result.actual_model}")
        print(f"  fallback_used    : {result.fallback_used}")
        print(
            f"  tokens (in/out)  : {result.prompt_tokens}/{result.completion_tokens} "
            f"(reasoning={result.reasoning_tokens}, est={result.tokens_estimated})"
        )
        print(f"  latency_ms       : {result.latency_ms}")
        print(f"  excerpt          : {result.content[:140]}...")

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
