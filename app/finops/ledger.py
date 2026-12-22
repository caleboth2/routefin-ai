import math
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.finops.calculator import format_cost_str, quantize_cost

EventStatus = Literal["ok", "error", "rate_limited", "timeout"]
RouteTaken = Literal["cache", "simple", "complex"]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS finops_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL UNIQUE,
    timestamp TEXT NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT 'shop_fr_demo',
    route_taken TEXT NOT NULL CHECK (route_taken IN ('cache', 'simple', 'complex')),
    classifier_source TEXT NOT NULL DEFAULT 'unknown',
    requested_model TEXT,
    actual_model TEXT NOT NULL,
    fallback_triggered INTEGER NOT NULL DEFAULT 0 CHECK (fallback_triggered IN (0, 1)),
    tokens_in INTEGER NOT NULL CHECK (tokens_in >= 0),
    tokens_out INTEGER NOT NULL CHECK (tokens_out >= 0),
    reasoning_tokens INTEGER NOT NULL DEFAULT 0 CHECK (reasoning_tokens >= 0),
    tokens_estimated INTEGER NOT NULL DEFAULT 0 CHECK (tokens_estimated IN (0, 1)),
    real_cost_usd TEXT NOT NULL,
    shadow_cost_usd TEXT NOT NULL,
    baseline_shadow_cost_usd TEXT NOT NULL,
    saved_usd TEXT NOT NULL,
    router_overhead_ms REAL NOT NULL CHECK (router_overhead_ms >= 0),
    llm_latency_ms REAL NOT NULL CHECK (llm_latency_ms >= 0),
    cache_distance REAL,
    error_origin TEXT,
    status TEXT NOT NULL CHECK (status IN ('ok', 'error', 'rate_limited', 'timeout'))
);

CREATE INDEX IF NOT EXISTS idx_finops_events_timestamp
    ON finops_events (timestamp);
CREATE INDEX IF NOT EXISTS idx_finops_events_route_status
    ON finops_events (route_taken, status);
"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def percentile(values: list[float], pct: float) -> float:
    """Percentile par interpolation linéaire (méthode numpy/R-7)."""
    if not values:
        return 0.0
    if not 0.0 <= pct <= 100.0:
        raise ValueError("pct doit être compris entre 0 et 100.")
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 2)
    weight = rank - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 2)


class LedgerEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=4)
    timestamp: str = Field(default_factory=_utc_now_iso)
    tenant_id: str = "shop_fr_demo"
    route_taken: RouteTaken
    classifier_source: str = "unknown"
    requested_model: str | None = None
    actual_model: str
    fallback_triggered: bool = False
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    tokens_estimated: bool = False
    real_cost_usd: Decimal = Decimal("0")
    shadow_cost_usd: Decimal
    baseline_shadow_cost_usd: Decimal
    saved_usd: Decimal
    router_overhead_ms: float = Field(ge=0.0)
    llm_latency_ms: float = Field(ge=0.0)
    cache_distance: float | None = Field(default=None, ge=0.0, le=2.0)
    error_origin: str | None = None
    status: EventStatus = "ok"


class FinOpsSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_requests: int
    successful_requests: int
    error_requests: int
    cache_hits: int
    simple_requests: int
    complex_requests: int
    cache_hit_rate: float
    pct_simple: float
    pct_complex: float
    fallback_count: int
    estimated_token_events: int
    total_tokens_in: int
    total_tokens_out: int
    total_reasoning_tokens: int
    total_real_cost_usd: Decimal
    total_shadow_cost_usd: Decimal
    total_baseline_shadow_cost_usd: Decimal
    total_saved_usd: Decimal
    total_saved_pct: float
    p50_ms: float
    p95_ms: float
    router_overhead_p50_ms: float
    router_overhead_p95_ms: float
    llm_latency_p50_ms: float
    llm_latency_p95_ms: float


class FinOpsLedger:
    """Persistance SQLite légère (WAL) avec agrégation exacte en Decimal."""

    def __init__(self, db_path: Path | str = "data/ledger.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.executescript(SCHEMA_SQL)

    def record(self, event: LedgerEvent) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO finops_events (
                    request_id, timestamp, tenant_id, route_taken,
                    classifier_source, requested_model, actual_model,
                    fallback_triggered, tokens_in, tokens_out,
                    reasoning_tokens, tokens_estimated, real_cost_usd,
                    shadow_cost_usd, baseline_shadow_cost_usd, saved_usd,
                    router_overhead_ms, llm_latency_ms, cache_distance,
                    error_origin, status
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    event.request_id,
                    event.timestamp,
                    event.tenant_id,
                    event.route_taken,
                    event.classifier_source,
                    event.requested_model,
                    event.actual_model,
                    int(event.fallback_triggered),
                    event.tokens_in,
                    event.tokens_out,
                    event.reasoning_tokens,
                    int(event.tokens_estimated),
                    format_cost_str(event.real_cost_usd),
                    format_cost_str(event.shadow_cost_usd),
                    format_cost_str(event.baseline_shadow_cost_usd),
                    format_cost_str(event.saved_usd),
                    event.router_overhead_ms,
                    event.llm_latency_ms,
                    event.cache_distance,
                    event.error_origin,
                    event.status,
                ),
            )

    def list_events(self, *, tenant_id: str | None = None) -> list[LedgerEvent]:
        query = "SELECT * FROM finops_events"
        params: tuple[str, ...] = ()
        if tenant_id is not None:
            query += " WHERE tenant_id = ?"
            params = (tenant_id,)
        query += " ORDER BY id ASC"
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            LedgerEvent(
                request_id=row["request_id"],
                timestamp=row["timestamp"],
                tenant_id=row["tenant_id"],
                route_taken=row["route_taken"],
                classifier_source=row["classifier_source"],
                requested_model=row["requested_model"],
                actual_model=row["actual_model"],
                fallback_triggered=bool(row["fallback_triggered"]),
                tokens_in=row["tokens_in"],
                tokens_out=row["tokens_out"],
                reasoning_tokens=row["reasoning_tokens"],
                tokens_estimated=bool(row["tokens_estimated"]),
                real_cost_usd=Decimal(row["real_cost_usd"]),
                shadow_cost_usd=Decimal(row["shadow_cost_usd"]),
                baseline_shadow_cost_usd=Decimal(row["baseline_shadow_cost_usd"]),
                saved_usd=Decimal(row["saved_usd"]),
                router_overhead_ms=row["router_overhead_ms"],
                llm_latency_ms=row["llm_latency_ms"],
                cache_distance=row["cache_distance"],
                error_origin=row["error_origin"],
                status=row["status"],
            )
            for row in rows
        ]

    def clear(self) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM finops_events")

    def summarize(self, *, tenant_id: str | None = None) -> FinOpsSummary:
        events = self.list_events(tenant_id=tenant_id)
        total = len(events)
        ok_events = [e for e in events if e.status == "ok"]
        ok_count = len(ok_events)
        err_count = total - ok_count

        cache_hits = sum(1 for e in ok_events if e.route_taken == "cache")
        simple_count = sum(1 for e in ok_events if e.route_taken == "simple")
        complex_count = sum(1 for e in ok_events if e.route_taken == "complex")

        real_total = quantize_cost(sum((e.real_cost_usd for e in ok_events), start=Decimal("0")))
        shadow_total = quantize_cost(
            sum((e.shadow_cost_usd for e in ok_events), start=Decimal("0"))
        )
        baseline_total = quantize_cost(
            sum((e.baseline_shadow_cost_usd for e in ok_events), start=Decimal("0"))
        )
        saved_total = quantize_cost(sum((e.saved_usd for e in ok_events), start=Decimal("0")))

        saved_pct = (
            float(((saved_total / baseline_total) * Decimal("100")).quantize(Decimal("0.01")))
            if baseline_total > 0
            else 0.0
        )

        total_latencies = [e.router_overhead_ms + e.llm_latency_ms for e in ok_events]
        overheads = [e.router_overhead_ms for e in ok_events]
        llm_latencies = [e.llm_latency_ms for e in ok_events if e.route_taken != "cache"]

        def _pct(count: int) -> float:
            return round((count / ok_count) * 100.0, 2) if ok_count else 0.0

        return FinOpsSummary(
            total_requests=total,
            successful_requests=ok_count,
            error_requests=err_count,
            cache_hits=cache_hits,
            simple_requests=simple_count,
            complex_requests=complex_count,
            cache_hit_rate=_pct(cache_hits),
            pct_simple=_pct(simple_count),
            pct_complex=_pct(complex_count),
            fallback_count=sum(1 for e in ok_events if e.fallback_triggered),
            estimated_token_events=sum(1 for e in ok_events if e.tokens_estimated),
            total_tokens_in=sum(e.tokens_in for e in ok_events),
            total_tokens_out=sum(e.tokens_out for e in ok_events),
            total_reasoning_tokens=sum(e.reasoning_tokens for e in ok_events),
            total_real_cost_usd=real_total,
            total_shadow_cost_usd=shadow_total,
            total_baseline_shadow_cost_usd=baseline_total,
            total_saved_usd=saved_total,
            total_saved_pct=saved_pct,
            p50_ms=percentile(total_latencies, 50.0),
            p95_ms=percentile(total_latencies, 95.0),
            router_overhead_p50_ms=percentile(overheads, 50.0),
            router_overhead_p95_ms=percentile(overheads, 95.0),
            llm_latency_p50_ms=percentile(llm_latencies, 50.0),
            llm_latency_p95_ms=percentile(llm_latencies, 95.0),
        )
