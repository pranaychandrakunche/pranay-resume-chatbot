"""In-memory per-IP rate limit for chat routes.

Fine for one App Service instance. Counts reset when the process restarts.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from app.config import get_settings

_lock = threading.Lock()
_hits: dict[str, deque[float]] = defaultdict(deque)


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def allow(ip: str, limit: int, window_seconds: int, now: float | None = None) -> tuple[bool, int]:
    """Return (allowed, seconds until a slot frees)."""
    now = time.monotonic() if now is None else now
    cutoff = now - window_seconds
    with _lock:
        q = _hits[ip]
        while q and q[0] <= cutoff:
            q.popleft()
        if len(q) >= limit:
            retry_after = max(1, int(q[0] + window_seconds - now) + 1)
            return False, retry_after
        q.append(now)
        return True, 0


def enforce_chat_rate_limit(request: Request) -> None:
    settings = get_settings()
    ok, retry_after = allow(
        client_ip(request),
        settings.chat_rate_limit,
        settings.chat_rate_window_seconds,
    )
    if ok:
        return
    raise HTTPException(
        status_code=429,
        detail="Too many questions. Please wait a bit and try again.",
        headers={"Retry-After": str(retry_after)},
    )
