import asyncio
import json
import time
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from pydantic import BaseModel, ConfigDict, Field
from redisvl.extensions.cache.llm import SemanticCache
from redisvl.query.filter import Tag
from redisvl.utils.vectorize import CustomVectorizer

from app.cache.entities import (
    DEFAULT_BRANDS,
    EntityFingerprint,
    canonicalize_product_aliases,
    extract_entities,
    load_catalog_brands,
)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class CacheLookupResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hit: bool
    response: str | None = None
    matched_prompt: str | None = None
    distance: float | None = Field(default=None, ge=0.0, le=2.0)
    avoided_tokens_in: int = Field(default=0, ge=0)
    avoided_tokens_out: int = Field(default=0, ge=0)
    original_model: str | None = None
    bypassed: bool = False
    rejected_reason: str | None = None
    lookup_latency_ms: float = Field(default=0.0, ge=0.0)


def build_fastembed_vectorizer(
    *,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    cache_dir: Path | str = ".fastembed_cache",
    threads: int | None = 2,
) -> CustomVectorizer:
    """Construit un CustomVectorizer RedisVL adossé à FastEmbed (ONNX CPU)."""
    model_path = Path(cache_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    embedder = TextEmbedding(
        model_name=model_name,
        cache_dir=str(model_path),
        threads=threads,
    )

    def _embed_one(text: str, **_: Any) -> list[float]:
        vec = next(embedder.embed([canonicalize_product_aliases(text)]))
        return [float(x) for x in vec.tolist()]

    def _embed_many(texts: list[str], **_: Any) -> list[list[float]]:
        normalized = [canonicalize_product_aliases(t) for t in texts]
        return [[float(x) for x in vec.tolist()] for vec in embedder.embed(normalized)]

    async def _aembed_one(text: str, **_: Any) -> list[float]:
        return await asyncio.to_thread(_embed_one, text)

    async def _aembed_many(texts: list[str], **_: Any) -> list[list[float]]:
        return await asyncio.to_thread(_embed_many, texts)

    return CustomVectorizer(
        embed=_embed_one,
        embed_many=_embed_many,
        aembed=_aembed_one,
        aembed_many=_aembed_many,
        dtype="float32",
    )


def _parse_metadata(raw_meta: Any) -> dict[str, Any]:
    if isinstance(raw_meta, dict):
        return raw_meta
    if isinstance(raw_meta, str) and raw_meta.strip():
        try:
            loaded = json.loads(raw_meta)
            return loaded if isinstance(loaded, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


class EcommerceSemanticCache:
    """Cache sémantique Redis 8 + garde-fou déterministe anti-faux-positif."""

    def __init__(
        self,
        *,
        backend: SemanticCache,
        distance_threshold: float = 0.10,
        default_ttl_seconds: int = 3600,
        policy_ttl_seconds: int = 86_400,
        known_brands: set[str] | frozenset[str] = DEFAULT_BRANDS,
        num_candidates: int = 3,
    ) -> None:
        self._cache = backend
        self.distance_threshold = distance_threshold
        self.default_ttl_seconds = default_ttl_seconds
        self.policy_ttl_seconds = policy_ttl_seconds
        self._known_brands = known_brands
        self._num_candidates = num_candidates

    @classmethod
    def from_redis(
        cls,
        *,
        redis_url: str,
        cache_name: str = "routefin_semantic_cache",
        distance_threshold: float = 0.10,
        default_ttl_seconds: int = 3600,
        policy_ttl_seconds: int = 86_400,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        fastembed_cache_path: Path | str = ".fastembed_cache",
        catalog_path: Path | str = "data/catalog_fr.json",
        overwrite: bool = False,
    ) -> "EcommerceSemanticCache":
        vectorizer = build_fastembed_vectorizer(
            model_name=embedding_model,
            cache_dir=fastembed_cache_path,
        )
        # refresh_ttl_on_hit=False : empêche les prix/stocks périmés de
        # rester indéfiniment en cache malgré les lectures fréquentes.
        backend = SemanticCache(
            name=cache_name,
            redis_url=redis_url,
            vectorizer=vectorizer,
            distance_threshold=distance_threshold,
            ttl=default_ttl_seconds,
            filterable_fields=[
                {"name": "tenant_id", "type": "tag"},
                {"name": "category", "type": "tag"},
            ],
            overwrite=overwrite,
            refresh_ttl_on_hit=False,
        )
        return cls(
            backend=backend,
            distance_threshold=distance_threshold,
            default_ttl_seconds=default_ttl_seconds,
            policy_ttl_seconds=policy_ttl_seconds,
            known_brands=load_catalog_brands(catalog_path),
        )

    def _build_filter(
        self,
        *,
        tenant_id: str,
        category: str | None = None,
    ) -> Any:
        expr = Tag("tenant_id") == tenant_id
        if category:
            expr = expr & (Tag("category") == category)
        return expr

    def fingerprint(self, text: str) -> EntityFingerprint:
        return extract_entities(text, known_brands=self._known_brands)

    async def lookup(
        self,
        *,
        prompt: str,
        tenant_id: str,
        category: str | None = None,
        distance_threshold: float | None = None,
        enforce_entity_guard: bool = True,
    ) -> CacheLookupResult:
        started = time.perf_counter()
        incoming_fp = self.fingerprint(prompt)

        if enforce_entity_guard and incoming_fp.is_personal_order:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return CacheLookupResult(
                hit=False,
                bypassed=True,
                rejected_reason="personal_order",
                lookup_latency_ms=elapsed,
            )

        threshold = self.distance_threshold if distance_threshold is None else distance_threshold
        candidates = await self._cache.acheck(
            prompt=prompt,
            num_results=self._num_candidates,
            filter_expression=self._build_filter(
                tenant_id=tenant_id,
                category=category,
            ),
            distance_threshold=threshold,
            return_fields=["prompt", "response", "metadata", "vector_distance"],
        )
        elapsed = round((time.perf_counter() - started) * 1000, 2)

        if not candidates:
            return CacheLookupResult(hit=False, lookup_latency_ms=elapsed)

        first_conflict: str | None = None
        first_distance: float | None = None
        for candidate in candidates:
            matched_prompt = str(candidate.get("prompt", ""))
            raw_dist = candidate.get("vector_distance")
            distance = (
                round(max(0.0, min(2.0, float(raw_dist))), 6) if raw_dist is not None else None
            )
            if first_distance is None:
                first_distance = distance

            if enforce_entity_guard:
                cached_fp = self.fingerprint(matched_prompt)
                conflict = incoming_fp.conflicts_with(cached_fp)
                if conflict is not None:
                    if first_conflict is None:
                        first_conflict = conflict
                    continue

            meta = _parse_metadata(candidate.get("metadata"))
            return CacheLookupResult(
                hit=True,
                response=str(candidate.get("response", "")),
                matched_prompt=matched_prompt,
                distance=distance,
                avoided_tokens_in=int(meta.get("tokens_in", 0) or 0),
                avoided_tokens_out=int(meta.get("tokens_out", 0) or 0),
                original_model=meta.get("original_model"),
                lookup_latency_ms=elapsed,
            )

        return CacheLookupResult(
            hit=False,
            distance=first_distance,
            rejected_reason=first_conflict or "entity_mismatch",
            lookup_latency_ms=elapsed,
        )

    async def store(
        self,
        *,
        prompt: str,
        response: str,
        tenant_id: str,
        category: str = "general",
        tokens_in: int = 0,
        tokens_out: int = 0,
        original_model: str = "unknown",
        ttl_seconds: int | None = None,
    ) -> str | None:
        """Stocke une réponse non personnelle avec les tokens évitables."""
        if self.fingerprint(prompt).is_personal_order:
            return None

        ttl = ttl_seconds
        if ttl is None:
            ttl = self.policy_ttl_seconds if category == "policy" else self.default_ttl_seconds

        return await self._cache.astore(
            prompt=prompt,
            response=response,
            metadata={
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "original_model": original_model,
            },
            filters={
                "tenant_id": tenant_id,
                "category": category,
            },
            ttl=ttl,
        )

    async def clear(self) -> None:
        """Vide toutes les entrées du cache tout en conservant l'index."""
        await self._cache.aclear()

    async def drop(self) -> None:
        """Supprime toutes les entrées et détruit l'index vectoriel Redis."""
        await self._cache.adelete()

    async def aclose(self) -> None:
        """Ferme proprement la connexion asynchrone Redis."""
        await self._cache.adisconnect()
