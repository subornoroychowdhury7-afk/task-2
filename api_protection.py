"""Small single-process API protection for the local/demo HTTP server.

For internet-facing production deployments, enforce TLS, distributed rate limits,
and identity controls at a reverse proxy or API gateway as well.
"""
from __future__ import annotations

import hmac
import os
import time
from collections import defaultdict, deque
from ipaddress import ip_address
from threading import Lock
from typing import Callable


def is_loopback_host(host: str) -> bool:
    """Return True only for loopback addresses or localhost."""
    if host.strip().lower() == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


class ApiProtector:
    """Bearer-token check and bounded sliding-window rate limit per client IP."""

    def __init__(
        self,
        token: str | None = None,
        limit_per_minute: int = 120,
        *,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if token is not None and len(token.encode("utf-8")) < 32:
            raise ValueError("REST API bearer token must contain at least 32 bytes.")
        if isinstance(limit_per_minute, bool) or not isinstance(limit_per_minute, int) or limit_per_minute < 1:
            raise ValueError("REST API rate limit must be a positive integer.")
        if window_seconds <= 0:
            raise ValueError("Rate-limit window must be positive.")
        self.token = token
        self.limit_per_minute = limit_per_minute
        self.window_seconds = float(window_seconds)
        self.clock = clock
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    @classmethod
    def from_env(cls) -> "ApiProtector":
        raw_limit = os.environ.get("RESTAURANT_API_RATE_LIMIT_PER_MINUTE", "120")
        try:
            limit = int(raw_limit)
        except ValueError as exc:
            raise ValueError("RESTAURANT_API_RATE_LIMIT_PER_MINUTE must be an integer.") from exc
        token = os.environ.get("RESTAURANT_API_TOKEN") or None
        return cls(token=token, limit_per_minute=limit)

    def check_rate_limit(self, client_ip: str) -> tuple[int, dict[str, str]]:
        """Enforce the bounded sliding-window rate limit for one client IP."""
        now = self.clock()
        with self._lock:
            events = self._events[client_ip]
            cutoff = now - self.window_seconds
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit_per_minute:
                return 429, {"error": "Rate limit exceeded. Retry after the current one-minute window."}
            events.append(now)

            # Bound memory if arbitrary source addresses hit this single-process server.
            if len(self._events) > 10_000:
                stale = [ip for ip, queue in self._events.items() if not queue or queue[-1] <= cutoff]
                for ip in stale:
                    self._events.pop(ip, None)
        return 200, {}

    def authorize(self, authorization: str | None, client_ip: str) -> tuple[int, dict[str, str]]:
        """Return (HTTP status, response body); 200 means the request may proceed."""
        limit_status, limit_body = self.check_rate_limit(client_ip)
        if limit_status != 200:
            return limit_status, limit_body

        if self.token is not None:
            expected = f"Bearer {self.token}"
            supplied = authorization or ""
            if not hmac.compare_digest(supplied, expected):
                return 401, {"error": "Missing or invalid bearer token."}
        return 200, {}
