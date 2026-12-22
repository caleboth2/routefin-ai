"""Valide la qualité, l'équilibre et l'intégrité des datasets de benchmark.

Usage:
    uv run python benchmarks/validate_dataset.py
"""

import sys
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.cache.entities import (  # noqa: E402
    extract_entities,
    load_catalog_brands,
    normalize_text,
)
from app.router.hybrid_router import assess_complexity_n0  # noqa: E402

DatasetCategory = Literal["simple", "complex", "paraphrase", "semantic_trap"]
ExpectedTier = Literal["simple", "complex"]
ExpectedRoute = Literal["simple", "complex", "cache"]

EXPECTED_FULL_COUNTS = {
    "simple": 50,
    "complex": 25,
    "paraphrase": 15,
    "semantic_trap": 10,
}
EXPECTED_LIVE_COUNTS = {
    "simple": 22,
    "complex": 11,
    "paraphrase": 7,
    "semantic_trap": 5,
}
OPENROUTER_DAILY_FREE_CAP = 50


class BenchmarkRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[SCPT]\d{2}$")
    query: str = Field(min_length=5, max_length=600)
    category: DatasetCategory
    expected_tier: ExpectedTier
    expected_route: ExpectedRoute
    is_paraphrase_of: str | None = None
    must_not_cache_hit_with: str | None = None
    expected_facts: list[str] = Field(min_length=1)
    in_golden_live_45: bool = False

    @model_validator(mode="after")
    def validate_link_fields(self) -> "BenchmarkRow":
        if self.category == "paraphrase":
            if not self.is_paraphrase_of or self.must_not_cache_hit_with:
                raise ValueError(f"{self.id}: paraphrase doit définir is_paraphrase_of uniquement.")
            if self.expected_route != "cache":
                raise ValueError(f"{self.id}: expected_route doit valoir 'cache'.")
        elif self.category == "semantic_trap":
            if not self.must_not_cache_hit_with or self.is_paraphrase_of:
                raise ValueError(
                    f"{self.id}: semantic_trap doit définir must_not_cache_hit_with uniquement."
                )
            if self.expected_route == "cache":
                raise ValueError(f"{self.id}: un piège sémantique ne doit jamais cibler 'cache'.")
        else:
            if self.is_paraphrase_of or self.must_not_cache_hit_with:
                raise ValueError(f"{self.id}: liens de paire interdits hors paraphrase/trap.")
            if self.expected_route != self.expected_tier:
                raise ValueError(f"{self.id}: expected_route doit égaler expected_tier.")
        return self


def load_jsonl(path: Path) -> list[BenchmarkRow]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset introuvable : {path}")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [BenchmarkRow.model_validate_json(line) for line in lines]


def validate_dataset(
    rows: list[BenchmarkRow],
    *,
    expected_counts: dict[str, int],
    catalog_path: Path = ROOT / "data" / "catalog_fr.json",
    enforce_live_cap: bool = False,
) -> dict:
    brands = load_catalog_brands(catalog_path)
    errors: list[str] = []

    counts = Counter(r.category for r in rows)
    if dict(counts) != expected_counts:
        errors.append(f"Distribution invalide : {dict(counts)} != {expected_counts}")

    seen_ids: dict[str, int] = {}
    seen_queries: dict[str, str] = {}
    by_id: dict[str, BenchmarkRow] = {}
    n1_gray_calls = 0
    n0_mismatches: list[str] = []

    for idx, row in enumerate(rows):
        if row.id in seen_ids:
            errors.append(f"ID dupliqué : {row.id}")
        seen_ids[row.id] = idx
        by_id[row.id] = row

        norm_q = normalize_text(row.query)
        if norm_q in seen_queries:
            errors.append(f"Doublon textuel entre {seen_queries[norm_q]} et {row.id}")
        seen_queries[norm_q] = row.id

        assessment = assess_complexity_n0(row.query, known_brands=brands)
        if assessment.tier is None:
            if row.expected_route != "cache":
                n1_gray_calls += 1
        elif assessment.tier != row.expected_tier:
            n0_mismatches.append(f"{row.id}: N0={assessment.tier} != attendu={row.expected_tier}")

    for idx, row in enumerate(rows):
        if row.is_paraphrase_of is not None:
            seed_id = row.is_paraphrase_of
            if seed_id not in by_id:
                errors.append(f"{row.id}: graine introuvable ({seed_id})")
                continue
            if seen_ids[seed_id] >= idx:
                errors.append(f"{row.id}: la graine {seed_id} doit précéder la paraphrase")
            seed_fp = extract_entities(by_id[seed_id].query, known_brands=brands)
            para_fp = extract_entities(row.query, known_brands=brands)
            if seed_fp.is_personal_order or para_fp.is_personal_order:
                errors.append(f"{row.id}: une paraphrase ne peut cibler un suivi perso")
            conflict = seed_fp.conflicts_with(para_fp)
            if conflict is not None:
                errors.append(f"{row.id}: conflit d'entité ({conflict}) avec {seed_id}")

        if row.must_not_cache_hit_with is not None:
            seed_id = row.must_not_cache_hit_with
            if seed_id not in by_id:
                errors.append(f"{row.id}: graine piège introuvable ({seed_id})")
                continue
            if seen_ids[seed_id] >= idx:
                errors.append(f"{row.id}: la graine {seed_id} doit précéder le piège")
            seed_fp = extract_entities(by_id[seed_id].query, known_brands=brands)
            trap_fp = extract_entities(row.query, known_brands=brands)
            if seed_fp.conflicts_with(trap_fp) is None:
                errors.append(
                    f"{row.id}: le piège ne déclenche aucun conflit d'entité face à {seed_id}"
                )

    non_cache_count = sum(1 for r in rows if r.expected_route != "cache")
    estimated_live_calls = non_cache_count + n1_gray_calls
    if enforce_live_cap and estimated_live_calls > OPENROUTER_DAILY_FREE_CAP:
        errors.append(
            f"Budget OpenRouter dépassé : {estimated_live_calls} appels "
            f"estimés > {OPENROUTER_DAILY_FREE_CAP}/jour."
        )

    if n0_mismatches:
        errors.append("Désaccords routeur Niveau 0 : " + "; ".join(n0_mismatches))

    if errors:
        raise ValueError("\n".join(errors))

    return {
        "total": len(rows),
        "counts": dict(counts),
        "non_cache_queries": non_cache_count,
        "n1_gray_calls": n1_gray_calls,
        "estimated_live_openrouter_calls": estimated_live_calls,
    }


def main() -> int:
    full_path = ROOT / "benchmarks" / "dataset_ecommerce_fr.jsonl"
    live_path = ROOT / "benchmarks" / "golden_live_45.jsonl"

    full_rows = load_jsonl(full_path)
    live_rows = load_jsonl(live_path)

    full_stats = validate_dataset(
        full_rows,
        expected_counts=EXPECTED_FULL_COUNTS,
        enforce_live_cap=False,
    )
    live_stats = validate_dataset(
        live_rows,
        expected_counts=EXPECTED_LIVE_COUNTS,
        enforce_live_cap=True,
    )

    print("Validation dataset_ecommerce_fr.jsonl : OK")
    print(f"  total={full_stats['total']} | classes={full_stats['counts']}")
    print(
        f"  non_cache={full_stats['non_cache_queries']} | "
        f"zone_grise_N1={full_stats['n1_gray_calls']}"
    )
    print("\nValidation golden_live_45.jsonl : OK")
    print(f"  total={live_stats['total']} | classes={live_stats['counts']}")
    print(
        f"  appels_OpenRouter_estimes="
        f"{live_stats['estimated_live_openrouter_calls']}/"
        f"{OPENROUTER_DAILY_FREE_CAP} par jour "
        f"(dont {live_stats['n1_gray_calls']} N1 zone grise)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
