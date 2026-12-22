from pathlib import Path

from benchmarks.validate_dataset import (
    EXPECTED_FULL_COUNTS,
    EXPECTED_LIVE_COUNTS,
    load_jsonl,
    validate_dataset,
)

ROOT = Path(__file__).resolve().parent.parent.parent


def test_full_ecommerce_dataset_is_valid_and_stratified() -> None:
    rows = load_jsonl(ROOT / "benchmarks" / "dataset_ecommerce_fr.jsonl")
    stats = validate_dataset(
        rows,
        expected_counts=EXPECTED_FULL_COUNTS,
        enforce_live_cap=False,
    )
    assert stats["total"] == 100
    assert stats["counts"] == EXPECTED_FULL_COUNTS
    assert stats["non_cache_queries"] == 85


def test_golden_live_45_fits_within_openrouter_daily_free_cap() -> None:
    rows = load_jsonl(ROOT / "benchmarks" / "golden_live_45.jsonl")
    stats = validate_dataset(
        rows,
        expected_counts=EXPECTED_LIVE_COUNTS,
        enforce_live_cap=True,
    )
    assert stats["total"] == 45
    assert stats["counts"] == EXPECTED_LIVE_COUNTS
    assert stats["estimated_live_openrouter_calls"] <= 50
