import logging
import re
import sys
from typing import Any, Literal, TextIO

import structlog
from structlog.types import EventDict, WrappedLogger

LogFormat = Literal["auto", "console", "json"]
REDACTED = "[REDACTED]"
MAX_REDACTION_DEPTH = 6

SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "openrouter_api_key",
        "groq_api_key",
        "zai_api_key",
        "openai_api_key",
        "gemini_api_key",
        "admin_api_key",
        "authorization",
        "proxy_authorization",
        "x_api_key",
        "x_admin_key",
        "password",
        "passwd",
        "secret",
        "client_secret",
        "token",
        "access_token",
        "refresh_token",
        "bearer_token",
        "cookie",
        "set_cookie",
        "query",
        "raw_query",
        "prompt",
        "user_prompt",
        "system_prompt",
        "email",
        "phone",
        "address",
        "card_number",
        "iban",
    }
)

SENSITIVE_SUFFIXES: tuple[str, ...] = (
    "_api_key",
    "_apikey",
    "_secret",
    "_password",
    "_passwd",
)

SECRET_VALUE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"sk-or-v1-[A-Za-z0-9_-]{8,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bgsk_[A-Za-z0-9_-]{12,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bAIza[A-Za-z0-9_-]{20,}"), "[REDACTED_KEY]"),
    (
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
        "Bearer [REDACTED]",
    ),
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
)


def _is_sensitive_key(key: str) -> bool:
    norm = key.strip().lower().replace("-", "_")
    if norm in SENSITIVE_KEYS:
        return True
    return norm.endswith(SENSITIVE_SUFFIXES)


def _scrub_string(value: str) -> str:
    cleaned = value
    for pattern, replacement in SECRET_VALUE_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def _redact_value(value: Any, *, depth: int = 0) -> Any:
    if depth >= MAX_REDACTION_DEPTH:
        return value
    if isinstance(value, str):
        return _scrub_string(value)
    if isinstance(value, dict):
        return {
            k: (
                REDACTED
                if isinstance(k, str) and _is_sensitive_key(k)
                else _redact_value(v, depth=depth + 1)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(item, depth=depth + 1) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item, depth=depth + 1) for item in value)
    return value


def redact_sensitive_data(
    logger: WrappedLogger,
    method_name: str,
    event_dict: EventDict,
) -> EventDict:
    """Processeur structlog : masque secrets, headers auth et données brutes."""
    for key in list(event_dict.keys()):
        if key in ("_record", "_from_structlog"):
            continue
        if _is_sensitive_key(key):
            event_dict[key] = REDACTED
        else:
            event_dict[key] = _redact_value(event_dict[key])
    return event_dict


def resolve_json_mode(
    *,
    log_format: LogFormat = "auto",
    app_env: str = "dev",
) -> bool:
    if log_format == "json":
        return True
    if log_format == "console":
        return False
    return app_env == "prod"


def configure_logging(
    *,
    log_format: LogFormat = "auto",
    app_env: str = "dev",
    log_level: str = "INFO",
    stream: TextIO | None = None,
) -> None:
    """Configure structlog + stdlib logging (JSON en prod/Docker, console en dev)."""
    use_json = resolve_json_mode(log_format=log_format, app_env=app_env)
    level = getattr(logging, log_level.upper(), logging.INFO)

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
        redact_sensitive_data,
    ]

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=(app_env == "prod"),
    )

    if use_json:
        # format_exc_info puis redact_sensitive_data : scrubbe aussi les tracebacks.
        renderer_processors: list[structlog.types.Processor] = [
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.format_exc_info,
            redact_sensitive_data,
            structlog.processors.JSONRenderer(sort_keys=False),
        ]
    else:
        out_stream = stream if stream is not None else sys.stdout
        is_tty = bool(getattr(out_stream, "isatty", lambda: False)())
        renderer_processors = [
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.dev.ConsoleRenderer(colors=is_tty),
        ]

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=renderer_processors,
    )

    handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(level)

    # Unifie les logs Uvicorn (hors access log) dans le pipeline structlog.
    for logger_name in ("uvicorn", "uvicorn.error"):
        uvicorn_logger = logging.getLogger(logger_name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True

    # Évite les doublons non structurés : chaque requête API émet 1 événement JSON.
    access_logger = logging.getLogger("uvicorn.access")
    access_logger.handlers.clear()
    access_logger.propagate = False
    access_logger.disabled = True

    # Réduit le bruit HTTP interne (OpenRouter / OpenAI / Redis).
    for noisy_name in ("httpx", "httpcore"):
        logging.getLogger(noisy_name).setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.stdlib.get_logger(name)
