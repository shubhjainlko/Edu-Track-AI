"""
src/security - Modular Security & Resilience Package for Edu Track AI.

Includes:
- auth: Argon2id password hashing and Redis-backed HttpOnly session management
- rbac: Default-deny Role-Based Access Control (Admin, Teacher, Student)
- crypto: AES-256-GCM authenticated encryption and KMS-ready key provider
- api_keys: Hashed API key lifecycle, scope enforcement, and rate limiting
"""

try:
    from src.security.auth import (
        PasswordHasherConfig,
        hash_password_argon2,
        verify_password_argon2,
        needs_rehash_argon2,
        SessionStore,
        InMemorySessionStore,
        RedisSessionStore,
        SessionManager,
        build_session_cookie_attributes,
    )
except ImportError:
    pass

from src.security.rbac import (
    PermissionDeniedError,
    has_permission,
    require_permission,
    can_access_student_data,
    require_student_access,
    filter_authorized_students,
)

try:
    from src.security.crypto import (
        CryptoError,
        KeyProvider,
        EnvMasterKeyProvider,
        EphemeralKeyProvider,
        encrypt_aes_gcm,
        decrypt_aes_gcm,
        FieldEncryptor,
    )
except ImportError:
    pass
from src.security.api_keys import (
    APIKeyError,
    InvalidAPIKeyError,
    RevokedAPIKeyError,
    ExpiredAPIKeyError,
    InsufficientScopeError,
    RateLimitExceededError,
    APIKeyManager,
)

__all__ = [
    "PasswordHasherConfig",
    "hash_password_argon2",
    "verify_password_argon2",
    "needs_rehash_argon2",
    "SessionStore",
    "InMemorySessionStore",
    "RedisSessionStore",
    "SessionManager",
    "build_session_cookie_attributes",
    "PermissionDeniedError",
    "has_permission",
    "require_permission",
    "can_access_student_data",
    "require_student_access",
    "filter_authorized_students",
    "CryptoError",
    "KeyProvider",
    "EnvMasterKeyProvider",
    "EphemeralKeyProvider",
    "encrypt_aes_gcm",
    "decrypt_aes_gcm",
    "FieldEncryptor",
    "APIKeyError",
    "InvalidAPIKeyError",
    "RevokedAPIKeyError",
    "ExpiredAPIKeyError",
    "InsufficientScopeError",
    "RateLimitExceededError",
    "APIKeyManager",
]
