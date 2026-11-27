"""
src/security/api_keys.py - API Key Lifecycle, Scope Enforcement & Rate Limiting.

Stores only SHA-256 hashes + key prefixes (never raw API keys), and validates
active status, expiration, revocation, required permission scopes, and
sliding-window per-minute rate limits.
"""

import hashlib
import hmac
import secrets
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple


class APIKeyError(Exception):
    """Base exception for API key validation failures."""


class InvalidAPIKeyError(APIKeyError):
    """Raised when an API key is malformed or unrecognized."""


class RevokedAPIKeyError(APIKeyError):
    """Raised when an API key has been revoked or deactivated."""


class ExpiredAPIKeyError(APIKeyError):
    """Raised when an API key has passed its expiration timestamp."""


class InsufficientScopeError(APIKeyError):
    """Raised when an API key lacks the required permission scope."""


class RateLimitExceededError(APIKeyError):
    """Raised when an API key exceeds its configured per-minute request quota."""


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class APIKeyManager:
    """In-memory/injectable API key manager with hashing, scopes, TTL, and rate limiting."""

    def __init__(self) -> None:
        self._records: Dict[str, Dict[str, Any]] = {}  # key_id -> metadata (hash only)
        self._rate_windows: Dict[str, Deque[float]] = {}

    def generate_api_key(
        self,
        name: str,
        scopes: List[str],
        ttl_seconds: Optional[int] = None,
        rate_limit_per_minute: int = 60,
        now: Optional[float] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Generate a new API key. Returns `(raw_key, metadata)`.
        Only the SHA-256 hash and prefix are stored; `raw_key` is returned once.
        """
        if not name or not str(name).strip():
            raise ValueError("API key 'name' is required.")
        if rate_limit_per_minute <= 0:
            raise ValueError("'rate_limit_per_minute' must be positive.")

        ts = time.time() if now is None else float(now)
        key_id = secrets.token_hex(8)
        secret_part = secrets.token_urlsafe(24)
        raw_key = f"etk_{key_id}_{secret_part}"
        prefix = raw_key[:12]

        record = {
            "key_id": key_id,
            "name": str(name).strip(),
            "prefix": prefix,
            "key_hash": _hash_key(raw_key),
            "scopes": sorted({str(s).strip() for s in scopes if str(s).strip()}),
            "active": True,
            "revoked": False,
            "created_at": ts,
            "expires_at": (ts + int(ttl_seconds)) if ttl_seconds is not None else None,
            "rate_limit_per_minute": int(rate_limit_per_minute),
        }
        self._records[key_id] = record
        self._rate_windows[key_id] = deque()

        public_meta = {k: v for k, v in record.items() if k != "key_hash"}
        return raw_key, public_meta

    def revoke_api_key(self, key_id: str) -> bool:
        """Revoke an API key by its `key_id`."""
        rec = self._records.get(key_id)
        if not rec:
            return False
        rec["revoked"] = True
        rec["active"] = False
        return True

    def validate_api_key(
        self,
        raw_key: str,
        required_scope: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Validate an incoming API key against hash, revocation, expiration,
        required scope, and sliding 60-second rate limit.
        """
        if not isinstance(raw_key, str) or not raw_key.startswith("etk_"):
            raise InvalidAPIKeyError("Malformed API key.")

        parts = raw_key.split("_", 2)
        if len(parts) != 3:
            raise InvalidAPIKeyError("Malformed API key.")
        key_id = parts[1]

        rec = self._records.get(key_id)
        if not rec:
            raise InvalidAPIKeyError("Unrecognized API key.")

        candidate_hash = _hash_key(raw_key)
        if not hmac.compare_digest(candidate_hash, rec["key_hash"]):
            raise InvalidAPIKeyError("Invalid API key.")

        if rec["revoked"] or not rec["active"]:
            raise RevokedAPIKeyError("API key has been revoked.")

        ts = time.time() if now is None else float(now)
        if rec["expires_at"] is not None and ts >= float(rec["expires_at"]):
            raise ExpiredAPIKeyError("API key has expired.")

        if required_scope and required_scope not in rec["scopes"]:
            raise InsufficientScopeError(
                f"API key lacks required scope '{required_scope}'."
            )

        # Sliding 60-second rate limit check
        window = self._rate_windows.setdefault(key_id, deque())
        cutoff = ts - 60.0
        while window and window[0] <= cutoff:
            window.popleft()
        if len(window) >= rec["rate_limit_per_minute"]:
            raise RateLimitExceededError(
                f"Rate limit exceeded ({rec['rate_limit_per_minute']} req/min)."
            )
        window.append(ts)

        return {k: v for k, v in rec.items() if k != "key_hash"}
