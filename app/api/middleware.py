import re
from uuid import uuid4

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

REQUEST_ID_HEADER = b"x-request-id"
SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{4,64}\Z")


def resolve_request_id(raw_value: str | None) -> str:
    """Valide un X-Request-ID entrant ou génère un identifiant sûr."""
    if raw_value:
        candidate = raw_value.strip()
        if SAFE_REQUEST_ID_RE.fullmatch(candidate):
            return candidate
    return f"req-{uuid4().hex[:12]}"


class RequestContextMiddleware:
    """Middleware ASGI pur : injecte et renvoie X-Request-ID + contextvars."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming: str | None = None
        for key, value in scope.get("headers", []):
            if key.lower() == REQUEST_ID_HEADER:
                incoming = value.decode("latin-1", errors="ignore")
                break

        request_id = resolve_request_id(incoming)
        state = scope.setdefault("state", {})
        state["request_id"] = request_id

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    (k, v) for k, v in message.get("headers", []) if k.lower() != REQUEST_ID_HEADER
                ]
                headers.append((REQUEST_ID_HEADER, request_id.encode("ascii")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            structlog.contextvars.clear_contextvars()
