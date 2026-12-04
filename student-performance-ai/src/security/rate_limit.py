"""
src/security/rate_limit.py - Thread-safe Sliding-Window Rate Limiter for Edu Track AI.

Provides per-account, per-session, and per-action throttling with 429-style
structured feedback without leaking internal server details.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of a rate-limit check."""

    allowed: bool
    remaining: int
    retry_after_seconds: float
    message: str


class SlidingWindowRateLimiter:
    """In-memory, thread-safe sliding-window rate limiter keyed by bucket string."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = {}

    def check(
        self,
        bucket_key: str,
        max_calls: int,
        window_seconds: float,
        now_ts: Optional[float] = None,
    ) -> RateLimitDecision:
        """
        Check and record a request against `bucket_key`.

        Returns RateLimitDecision(allowed=False, retry_after_seconds=...) when
        calls within the trailing `window_seconds` reach `max_calls`.
        """
        if max_calls <= 0 or window_seconds <= 0:
            return RateLimitDecision(True, 0, 0.0, "OK")

        now = time.time() if now_ts is None else float(now_ts)
        cutoff = now - float(window_seconds)

        with self._lock:
            if len(self._buckets) > 2000:
                stale_keys = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
                for k in stale_keys:
                    self._buckets.pop(k, None)
            q = self._buckets.setdefault(bucket_key, deque())
            while q and q[0] <= cutoff:
                q.popleft()

            if len(q) >= max_calls:
                retry_after = max(1.0, (q[0] + float(window_seconds)) - now)
                return RateLimitDecision(
                    allowed=False,
                    remaining=0,
                    retry_after_seconds=retry_after,
                    message=(
                        f"Rate limit (429): Too many requests. "
                        f"Please wait {int(retry_after)}s before trying again."
                    ),
                )

            q.append(now)
            remaining = max(0, max_calls - len(q))
            return RateLimitDecision(True, remaining, 0.0, "OK")

    def reset(self, bucket_key: Optional[str] = None) -> None:
        """Clear a specific bucket or all rate-limit buckets."""
        with self._lock:
            if bucket_key is None:
                self._buckets.clear()
            else:
                self._buckets.pop(bucket_key, None)


_APP_RATE_LIMITER = SlidingWindowRateLimiter()


def get_app_rate_limiter() -> SlidingWindowRateLimiter:
    """Return the shared process-wide SlidingWindowRateLimiter."""
    return _APP_RATE_LIMITER
