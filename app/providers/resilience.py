import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Literal, TypeVar

from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from app.providers.base import LLMProviderError

logger = logging.getLogger(__name__)

T = TypeVar("T")
RateLimitKind = Literal["client_rpm", "client_daily", "upstream_pool", "unknown"]

DAILY_LIMIT_MARKERS = (
    "free-models-per-day",
    "per-day",
    "per_day",
    "daily",
)


def parse_int_header(value: str | None) -> int | None:
    if value is None or not value.strip():
        return None
    try:
        return int(float(value.strip()))
    except ValueError:
        return None


def parse_retry_after_seconds(
    value: str | float | int | None,
    *,
    now_epoch: float | None = None,
) -> float | None:
    """Parse Retry-After (secondes numériques ou date HTTP RFC 9110)."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    raw = value.strip()
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        target = parsedate_to_datetime(raw)
        if target.tzinfo is None:
            target = target.replace(tzinfo=UTC)
        current = time.time() if now_epoch is None else now_epoch
        return max(0.0, target.timestamp() - current)
    except (TypeError, ValueError, OverflowError):
        return None


def seconds_until_reset_ms(
    reset_ms: int | None,
    *,
    now_epoch: float | None = None,
) -> float:
    """Calcule l'attente jusqu'à X-RateLimit-Reset (ms) ou 00:00 UTC."""
    current = time.time() if now_epoch is None else now_epoch
    if reset_ms is not None and reset_ms > 0:
        # OpenRouter envoie des millisecondes ; tolère les secondes (10 chiffres).
        reset_epoch = reset_ms / 1000.0 if reset_ms > 100_000_000_000 else float(reset_ms)
        return max(0.0, reset_epoch - current)

    now_dt = datetime.fromtimestamp(current, tz=UTC)
    next_midnight = (now_dt + timedelta(days=1)).replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )
    return max(1.0, (next_midnight - now_dt).total_seconds())


def classify_rate_limit(
    *,
    status_code: int | None,
    error_origin: str | None = None,
    limit_source: str | None = None,
    message: str = "",
    rate_limit_remaining: int | None = None,
    rate_limit_reset_ms: int | None = None,
    now_epoch: float | None = None,
) -> RateLimitKind | None:
    """Distingue 429 quotidien, 429 RPM client et saturation pool upstream."""
    if status_code != 429:
        return None

    origin_norm = (error_origin or "").strip().lower()
    source_norm = (limit_source or "").strip().lower()
    msg_norm = message.strip().lower()

    if any(marker in source_norm for marker in DAILY_LIMIT_MARKERS) or any(
        marker in msg_norm for marker in DAILY_LIMIT_MARKERS
    ):
        return "client_daily"

    if (
        source_norm == "upstream_provider_shared_pool"
        or origin_norm == "provider"
        or "temporarily rate-limited upstream" in msg_norm
    ):
        return "upstream_pool"

    if rate_limit_remaining == 0 and rate_limit_reset_ms is not None:
        wait_sec = seconds_until_reset_ms(rate_limit_reset_ms, now_epoch=now_epoch)
        if wait_sec > 120.0:
            return "client_daily"
        return "client_rpm"

    if (
        source_norm == "openrouter_free_tier_per_minute"
        or origin_norm == "client"
        or rate_limit_remaining == 0
    ):
        return "client_rpm"

    return "unknown"


class AsyncRateLimiter:
    """Limiteur asynchrone (Semaphore + espacement minimal entre appels).

    Par défaut : max_concurrency=1 et min_interval_sec=3.5 (~17,1 RPM),
    ce qui laisse une marge de sécurité sous le plafond OpenRouter de 20 RPM.
    """

    def __init__(
        self,
        *,
        min_interval_sec: float = 3.5,
        max_concurrency: int = 1,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if min_interval_sec < 0.0:
            raise ValueError("min_interval_sec doit être >= 0.")
        if max_concurrency < 1:
            raise ValueError("max_concurrency doit être >= 1.")
        self.min_interval_sec = min_interval_sec
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._lock = asyncio.Lock()
        self._clock = clock
        self._sleep = sleep
        self._last_started: float | None = None

    async def __aenter__(self) -> "AsyncRateLimiter":
        await self._semaphore.acquire()
        try:
            if self.min_interval_sec > 0.0:
                async with self._lock:
                    now = self._clock()
                    if self._last_started is not None:
                        elapsed = now - self._last_started
                        wait_for = self.min_interval_sec - elapsed
                        if wait_for > 0.0:
                            await self._sleep(wait_for)
                    self._last_started = self._clock()
        except BaseException:
            self._semaphore.release()
            raise
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self._semaphore.release()


class CircuitBreaker:
    """Circuit breaker léger par clé (modèle ou quota quotidien provider)."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold doit être >= 1.")
        if cooldown_seconds <= 0.0:
            raise ValueError("cooldown_seconds doit être > 0.")
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._failures: dict[str, int] = {}
        self._open_until: dict[str, float] = {}

    def is_open(self, key: str) -> bool:
        deadline = self._open_until.get(key)
        if deadline is None:
            return False
        if self._clock() >= deadline:
            # Période écoulée : passe en half-open (autorise un appel sonde).
            return False
        return True

    def remaining_cooldown(self, key: str) -> float:
        deadline = self._open_until.get(key)
        if deadline is None:
            return 0.0
        return max(0.0, deadline - self._clock())

    def record_success(self, key: str) -> None:
        self._failures.pop(key, None)
        self._open_until.pop(key, None)

    def record_failure(
        self,
        key: str,
        *,
        cooldown_seconds: float | None = None,
        trip_immediately: bool = False,
    ) -> bool:
        """Enregistre un échec ; retourne True si le circuit vient de s'ouvrir."""
        count = self._failures.get(key, 0) + 1
        self._failures[key] = count
        if trip_immediately or count >= self.failure_threshold:
            duration = (
                self.cooldown_seconds if cooldown_seconds is None else max(1.0, cooldown_seconds)
            )
            self._open_until[key] = self._clock() + duration
            return True
        return False


def should_retry_same_model(
    exc: BaseException,
    *,
    max_retry_wait_seconds: float = 8.0,
) -> bool:
    """Décide si tenacity doit retenter LE MÊME modèle.

    - Jamais sur 400 / 401 / 402 / 403.
    - Jamais sur 429 quotidien (reset à 00:00 UTC).
    - Jamais sur saturation pool upstream (bascule fallback immédiate).
    - Jamais si Retry-After dépasse le budget d'attente max par requête.
    """
    if not isinstance(exc, LLMProviderError):
        return False
    if exc.status_code in (400, 401, 402, 403):
        return False
    if exc.rate_limit_kind in ("client_daily", "upstream_pool"):
        return False
    if exc.retry_after_seconds is not None and exc.retry_after_seconds > max_retry_wait_seconds:
        return False
    return bool(exc.retryable)


class ResilientExecutor:
    """Combine Rate Limiter, Circuit Breaker et retries tenacity ciblés."""

    def __init__(
        self,
        *,
        rate_limiter: AsyncRateLimiter | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        max_attempts: int = 3,
        max_retry_wait_seconds: float = 8.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now_epoch: Callable[[], float] = time.time,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts doit être >= 1.")
        self.rate_limiter = rate_limiter or AsyncRateLimiter()
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self.max_attempts = max_attempts
        self.max_retry_wait_seconds = max_retry_wait_seconds
        self._sleep = sleep
        self._now_epoch = now_epoch

    def daily_key(self, provider: str) -> str:
        return f"{provider}:__free_daily__"

    def model_key(self, provider: str, model_id: str) -> str:
        return f"{provider}:{model_id}"

    def is_blocked(self, *, provider: str, model_id: str) -> str | None:
        if self.circuit_breaker.is_open(self.daily_key(provider)):
            return "daily_quota_open"
        if self.circuit_breaker.is_open(self.model_key(provider, model_id)):
            return "model_circuit_open"
        return None

    def _build_wait(self) -> Callable[[RetryCallState], float]:
        backoff = wait_random_exponential(
            multiplier=1.0,
            max=self.max_retry_wait_seconds,
        )

        def _wait(retry_state: RetryCallState) -> float:
            outcome = retry_state.outcome
            exc = outcome.exception() if outcome is not None else None
            if (
                isinstance(exc, LLMProviderError)
                and exc.retry_after_seconds is not None
                and exc.retry_after_seconds > 0.0
            ):
                return min(exc.retry_after_seconds, self.max_retry_wait_seconds)
            return min(float(backoff(retry_state)), self.max_retry_wait_seconds)

        return _wait

    def _log_error(
        self,
        *,
        provider: str,
        model_id: str,
        exc: LLMProviderError,
        attempt: int,
    ) -> None:
        if exc.status_code == 429:
            logger.warning(
                "rate_limit_hit provider=%s model=%s kind=%s origin=%s "
                "limit_source=%s remaining=%s reset_ms=%s retry_after_s=%s "
                "attempt=%s",
                provider,
                model_id,
                exc.rate_limit_kind,
                exc.error_origin,
                exc.limit_source,
                exc.rate_limit_remaining,
                exc.rate_limit_reset_ms,
                exc.retry_after_seconds,
                attempt,
            )
            return
        logger.warning(
            "llm_call_failed provider=%s model=%s status=%s retryable=%s attempt=%s",
            provider,
            model_id,
            exc.status_code,
            exc.retryable,
            attempt,
        )

    async def call(
        self,
        *,
        provider: str,
        model_id: str,
        operation: Callable[[], Awaitable[T]],
    ) -> T:
        d_key = self.daily_key(provider)
        m_key = self.model_key(provider, model_id)
        blocked_reason = self.is_blocked(provider=provider, model_id=model_id)
        if blocked_reason is not None:
            key = d_key if blocked_reason == "daily_quota_open" else m_key
            cooldown = round(self.circuit_breaker.remaining_cooldown(key), 1)
            raise LLMProviderError(
                f"Circuit ouvert ({blocked_reason}) pour {provider}/{model_id} "
                f"(reprise estimée dans {cooldown} s).",
                provider=provider,
                status_code=429 if blocked_reason == "daily_quota_open" else 503,
                error_origin=("client" if blocked_reason == "daily_quota_open" else "provider"),
                rate_limit_kind=("client_daily" if blocked_reason == "daily_quota_open" else None),
                retryable=False,
            )

        retrying = AsyncRetrying(
            stop=stop_after_attempt(self.max_attempts),
            wait=self._build_wait(),
            retry=retry_if_exception(
                lambda exc: should_retry_same_model(
                    exc,
                    max_retry_wait_seconds=self.max_retry_wait_seconds,
                )
            ),
            sleep=self._sleep,
            reraise=True,
        )

        async for attempt in retrying:
            with attempt:
                attempt_no = attempt.retry_state.attempt_number
                try:
                    async with self.rate_limiter:
                        result = await operation()
                except LLMProviderError as exc:
                    self._log_error(
                        provider=provider,
                        model_id=model_id,
                        exc=exc,
                        attempt=attempt_no,
                    )
                    if exc.rate_limit_kind == "client_daily":
                        wait_s = seconds_until_reset_ms(
                            exc.rate_limit_reset_ms,
                            now_epoch=self._now_epoch(),
                        )
                        self.circuit_breaker.record_failure(
                            d_key,
                            cooldown_seconds=wait_s,
                            trip_immediately=True,
                        )
                    elif exc.rate_limit_kind == "upstream_pool":
                        self.circuit_breaker.record_failure(
                            m_key,
                            cooldown_seconds=self.circuit_breaker.cooldown_seconds,
                            trip_immediately=True,
                        )
                    elif exc.retryable:
                        self.circuit_breaker.record_failure(m_key)
                    raise

                self.circuit_breaker.record_success(m_key)
                self.circuit_breaker.record_success(d_key)
                return result

        raise RuntimeError("Boucle AsyncRetrying terminée sans résultat ni erreur.")
