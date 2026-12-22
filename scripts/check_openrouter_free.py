"""Audit des modèles :free actifs sur OpenRouter et statut de la clé API.

Usage:
    uv run python scripts/check_openrouter_free.py
    uv run python scripts/check_openrouter_free.py --strict-registry
"""

import argparse
import asyncio
import sys
from decimal import Decimal
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.finops.registry import load_model_registry  # noqa: E402

OPENROUTER_BASE = "https://openrouter.ai/api/v1"


async def fetch_free_models(client: httpx.AsyncClient) -> list[dict]:
    response = await client.get(f"{OPENROUTER_BASE}/models")
    response.raise_for_status()
    payload = response.json()
    models = payload.get("data", [])
    free_models: list[dict] = []
    for item in models:
        model_id = str(item.get("id", ""))
        pricing = item.get("pricing") or {}
        prompt_raw = str(pricing.get("prompt", ""))
        completion_raw = str(pricing.get("completion", ""))
        if not model_id.endswith(":free"):
            continue
        try:
            is_zero = Decimal(prompt_raw) == 0 and Decimal(completion_raw) == 0
        except Exception:
            is_zero = False
        if is_zero:
            free_models.append(item)
    free_models.sort(key=lambda m: str(m.get("id", "")))
    return free_models


async def fetch_key_status(
    client: httpx.AsyncClient,
    api_key: str,
) -> dict:
    response = await client.get(
        f"{OPENROUTER_BASE}/key",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    response.raise_for_status()
    return response.json().get("data", {})


async def main(strict_registry: bool) -> int:
    settings = get_settings()
    registry = load_model_registry(settings.models_config_path)

    async with httpx.AsyncClient(timeout=20.0) as client:
        free_models = await fetch_free_models(client)
        live_ids = {str(m.get("id")) for m in free_models}

        print(f"Modèles :free actifs à 0 $/0 $ : {len(free_models)}")
        print("-" * 78)
        for m in free_models:
            ctx = m.get("context_length", "?")
            params = m.get("supported_parameters") or []
            so_ok = "structured_outputs" in params
            tools_ok = "tools" in params
            print(f"{m.get('id'):<50} ctx={str(ctx):<8} json={str(so_ok):<5} tools={tools_ok}")

        print("\nVérification de la clé OpenRouter (/api/v1/key) :")
        if settings.has_valid_key(settings.openrouter_api_key):
            secret = settings.openrouter_api_key.get_secret_value()  # type: ignore[union-attr]
            key_data = await fetch_key_status(client, secret)
            print(f"  is_free_tier    : {key_data.get('is_free_tier')}")
            print(f"  usage_daily ($) : {key_data.get('usage_daily')}")
            print(f"  limit ($)       : {key_data.get('limit')}")
            print(f"  limit_remaining : {key_data.get('limit_remaining')}")
            print(
                "  note            : /api/v1/key suit les dépenses USD ; "
                "le plafond :free est de 20 RPM et 50 req/j "
                "(1 000 req/j après >= 10 $ de crédits cumulés)."
            )
        else:
            print(
                "  Aucune OPENROUTER_API_KEY réelle configurée "
                "(audit catalogue effectué sans authentification)."
            )

    print("\nVérification de config/models.yaml :")
    missing: list[str] = []
    for tier_name in ("simple", "complex"):
        for spec in registry.iter_chain(tier_name):
            if spec.provider != "openrouter":
                print(f"  [SKIP] {tier_name}: {spec.provider}/{spec.model_id}")
                continue
            status = "OK" if spec.model_id in live_ids else "ABSENT"
            print(f"  [{status:<6}] {tier_name}: {spec.model_id}")
            if status != "OK":
                missing.append(spec.model_id)

    if missing and strict_registry:
        print(
            f"\nERREUR : {len(missing)} modèle(s) absent(s) du catalogue OpenRouter : {missing}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Audite les modèles OpenRouter :free et models.yaml."
    )
    parser.add_argument(
        "--strict-registry",
        action="store_true",
        help="Retourne un code 1 si un modèle de models.yaml est absent.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.strict_registry)))
