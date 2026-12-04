"""
src/security/auth.py - Argon2id Password Security & Redis Session Management.

Provides:
- Argon2id (Type.ID) password hashing, verification, and transparent rehash detection.
- Cryptographically random session IDs stored in Redis (with an injectable/mockable
  SessionStore interface for unit tests without a live Redis server).
- HttpOnly, Secure, SameSite cookie attribute builder and session rotation on login
  or privilege/role changes.
"""

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol

try:
    from argon2 import PasswordHasher, Type
    from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
    _ARGON2_AVAILABLE = True
except ImportError:
    PasswordHasher = None  # type: ignore[assignment,misc]
    Type = None  # type: ignore[assignment,misc]
    InvalidHashError = ValueError  # type: ignore[assignment,misc]
    VerificationError = ValueError  # type: ignore[assignment,misc]
    VerifyMismatchError = ValueError  # type: ignore[assignment,misc]
    _ARGON2_AVAILABLE = False


@dataclass(frozen=True)
class PasswordHasherConfig:
    """OWASP-aligned high-concurrency Argon2id configuration (19 MiB)."""
    time_cost: int = 2
    memory_cost: int = 19456  # 19 MiB
    parallelism: int = 1
    hash_len: int = 32
    salt_len: int = 16


_ARGON2_SEMAPHORE = threading.BoundedSemaphore(value=max(4, min(32, (os.cpu_count() or 4) * 2)))


def _build_hasher(config: Optional[PasswordHasherConfig] = None) -> Any:
    if not _ARGON2_AVAILABLE or PasswordHasher is None or Type is None:
        return None
    cfg = config or PasswordHasherConfig()
    return PasswordHasher(
        time_cost=cfg.time_cost,
        memory_cost=cfg.memory_cost,
        parallelism=cfg.parallelism,
        hash_len=cfg.hash_len,
        salt_len=cfg.salt_len,
        type=Type.ID,
    )


_DEFAULT_HASHER = _build_hasher()


def _scrypt_fallback_hash(password: str, salt_hex: Optional[str] = None) -> str:
    salt_bytes = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt_bytes,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )
    return f"$scrypt_fallback${salt_bytes.hex()}${dk.hex()}"


def hash_password_argon2(
    password: str,
    config: Optional[PasswordHasherConfig] = None,
) -> str:
    """Hash a plaintext password using Argon2id (or scrypt fallback when argon2-cffi is absent)."""
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be a non-empty string.")
    hasher = _DEFAULT_HASHER if config is None else _build_hasher(config)
    if hasher is None:
        return _scrypt_fallback_hash(password)
    with _ARGON2_SEMAPHORE:
        return hasher.hash(password)


def verify_password_argon2(
    password: str,
    encoded_hash: str,
    config: Optional[PasswordHasherConfig] = None,
) -> bool:
    """
    Verify a plaintext password against an Argon2id or scrypt fallback hash.
    Catches missing-argon2 or mismatch errors cleanly without crashing.
    """
    if not isinstance(password, str) or not password or not isinstance(encoded_hash, str) or not encoded_hash:
        return False
    if encoded_hash.startswith("$scrypt_fallback$"):
        parts = encoded_hash.split("$")
        if len(parts) != 4:
            return False
        _, _, salt_hex, _ = parts
        try:
            candidate = _scrypt_fallback_hash(password, salt_hex=salt_hex)
            return hmac.compare_digest(candidate, encoded_hash)
        except Exception:
            return False

    hasher = _DEFAULT_HASHER if config is None else _build_hasher(config)
    if hasher is None:
        return False
    try:
        with _ARGON2_SEMAPHORE:
            return bool(hasher.verify(encoded_hash, password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def needs_rehash_argon2(
    encoded_hash: str,
    config: Optional[PasswordHasherConfig] = None,
) -> bool:
    """Return True if the stored hash should be re-hashed with updated parameters."""
    if not isinstance(encoded_hash, str) or not encoded_hash:
        return True
    hasher = _DEFAULT_HASHER if config is None else _build_hasher(config)
    if hasher is None:
        return False
    if encoded_hash.startswith("$scrypt_fallback$"):
        return True
    try:
        return bool(hasher.check_needs_rehash(encoded_hash))
    except InvalidHashError:
        return True


# ---------------------------------------------------------------------------
# Session Store Abstraction (Redis + In-Memory Test Implementation)
# ---------------------------------------------------------------------------

class SessionStore(Protocol):
    """Protocol for session persistence backends."""

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        ...

    def get(self, key: str) -> Optional[str]:
        ...

    def delete(self, key: str) -> bool:
        ...


class InMemorySessionStore:
    """Thread-safe/test-friendly in-memory session store with TTL expiration."""

    def __init__(self) -> None:
        self._data: Dict[str, tuple[str, float]] = {}

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        expires_at = time.time() + max(1, int(ttl_seconds))
        self._data[key] = (value, expires_at)

    def get(self, key: str) -> Optional[str]:
        entry = self._data.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if time.time() >= expires_at:
            self._data.pop(key, None)
            return None
        return value

    def delete(self, key: str) -> bool:
        return self._data.pop(key, None) is not None


class RedisSessionStore:
    """Redis-backed session store using SETEX/GET/DEL."""

    def __init__(self, redis_client: Any, key_prefix: str = "edutrack:sess:") -> None:
        self._redis = redis_client
        self._prefix = key_prefix

    def _k(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self._redis.setex(self._k(key), max(1, int(ttl_seconds)), value)

    def get(self, key: str) -> Optional[str]:
        raw = self._redis.get(self._k(key))
        if raw is None:
            return None
        if isinstance(raw, bytes):
            return raw.decode("utf-8")
        return str(raw)

    def delete(self, key: str) -> bool:
        deleted = self._redis.delete(self._k(key))
        return bool(deleted and int(deleted) > 0)


def build_session_cookie_attributes(
    session_id: str,
    ttl_seconds: int = 3600,
    https_enabled: bool = True,
    same_site: str = "Lax",
    cookie_name: str = "edutrack_session",
) -> Dict[str, Any]:
    """
    Build hardened cookie attributes enforcing HttpOnly, Secure (when HTTPS), and SameSite.
    """
    if same_site not in ("Lax", "Strict"):
        raise ValueError("same_site must be 'Lax' or 'Strict'.")
    return {
        "key": cookie_name,
        "value": session_id,
        "httponly": True,
        "secure": bool(https_enabled),
        "samesite": same_site,
        "max_age": max(1, int(ttl_seconds)),
        "path": "/",
    }


class SessionManager:
    """
    Manages authenticated user sessions with cryptographically random IDs,
    TTL expiration, session revocation, and session ID rotation on login/role change.
    """

    def __init__(
        self,
        store: Optional[SessionStore] = None,
        default_ttl_seconds: int = 3600,
        https_enabled: bool = True,
        same_site: str = "Lax",
    ) -> None:
        self.store: SessionStore = store if store is not None else InMemorySessionStore()
        self.default_ttl_seconds = int(default_ttl_seconds)
        self.https_enabled = bool(https_enabled)
        self.same_site = same_site

    def create_session(
        self,
        user_payload: Dict[str, Any],
        ttl_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Create a new session with a 256-bit cryptographically random session ID."""
        if not isinstance(user_payload, dict) or not user_payload.get("username"):
            raise ValueError("user_payload must include 'username'.")

        ttl = int(ttl_seconds or self.default_ttl_seconds)
        session_id = secrets.token_urlsafe(32)
        now = int(time.time())
        record = {
            "session_id": session_id,
            "username": str(user_payload["username"]),
            "role": str(user_payload.get("role", "")),
            "student_id": user_payload.get("student_id"),
            "full_name": str(user_payload.get("full_name", "")),
            "created_at": now,
            "expires_at": now + ttl,
        }
        self.store.set(session_id, json.dumps(record), ttl)
        return {
            "session": record,
            "cookie": build_session_cookie_attributes(
                session_id=session_id,
                ttl_seconds=ttl,
                https_enabled=self.https_enabled,
                same_site=self.same_site,
            ),
        }

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve an active session record or None if missing/expired/revoked."""
        if not session_id or not isinstance(session_id, str):
            return None
        raw = self.store.get(session_id)
        if not raw:
            return None
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if int(record.get("expires_at", 0)) <= int(time.time()):
            self.store.delete(session_id)
            return None
        return record

    def revoke_session(self, session_id: str) -> bool:
        """Immediately invalidate/revoke a session."""
        if not session_id:
            return False
        return self.store.delete(session_id)

    def rotate_session(
        self,
        old_session_id: str,
        updated_user_payload: Optional[Dict[str, Any]] = None,
        ttl_seconds: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Rotate session ID on privilege/role change or re-authentication.
        Revokes the old session ID and issues a fresh cryptographically random ID.
        """
        existing = self.get_session(old_session_id)
        if existing is None and updated_user_payload is None:
            return None
        payload = dict(existing or {})
        if updated_user_payload:
            payload.update(updated_user_payload)
        self.revoke_session(old_session_id)
        return self.create_session(payload, ttl_seconds=ttl_seconds)
