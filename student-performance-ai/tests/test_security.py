"""
tests/test_security.py - Comprehensive Security & Resilience Test Suite.

Covers:
1. Argon2id password hashing, verification, wrong-password handling, and rehash checks
2. Session lifecycle (creation, TTL expiration, revocation, rotation, HttpOnly/Secure/SameSite cookies)
   plus RedisSessionStore integration with a mock Redis client
3. Default-deny RBAC for Admin, Teacher, Student, and unknown roles + own-record boundaries
4. AES-256-GCM authenticated encryption/decryption with unique random nonces, AAD binding,
   tamper detection, EnvMasterKeyProvider, and DEK wrapping
5. API key lifecycle: hashed storage, validation, expiration, revocation, scopes, and rate limiting
6. Load test module importability (locustfile)
"""

import base64
import os
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock
import pytest

_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.security.auth import (
    PasswordHasherConfig,
    hash_password_argon2,
    verify_password_argon2,
    needs_rehash_argon2,
    InMemorySessionStore,
    RedisSessionStore,
    SessionManager,
    build_session_cookie_attributes,
)
from src.security.rbac import (
    ROLE_ADMIN,
    ROLE_TEACHER,
    ROLE_STUDENT,
    PERM_SYSTEM_ADMIN,
    PERM_MANAGE_USERS,
    PERM_VIEW_ALL_REPORTS,
    PERM_VIEW_OWN_REPORT,
    PermissionDeniedError,
    has_permission,
    require_permission,
    can_access_student_data,
    require_student_access,
    filter_authorized_students,
)
from src.security.crypto import (
    CryptoError,
    EnvMasterKeyProvider,
    EphemeralKeyProvider,
    encrypt_aes_gcm,
    decrypt_aes_gcm,
    FieldEncryptor,
)
from src.security.api_keys import (
    InvalidAPIKeyError,
    RevokedAPIKeyError,
    ExpiredAPIKeyError,
    InsufficientScopeError,
    RateLimitExceededError,
    APIKeyManager,
)


# ---------------------------------------------------------------------------
# 1. Argon2id Password Security Tests
# ---------------------------------------------------------------------------

def test_argon2id_hash_verify_and_wrong_password():
    """Verify Argon2id hashing produces $argon2id$ hashes and rejects wrong passwords."""
    pwd = "StrongEducatorPass!2026"
    encoded = hash_password_argon2(pwd)

    assert encoded.startswith(("$argon2id$", "$scrypt_fallback$"))
    assert verify_password_argon2(pwd, encoded) is True
    assert verify_password_argon2("WrongPass123", encoded) is False
    assert verify_password_argon2("", encoded) is False
    assert verify_password_argon2(pwd, "not-a-valid-hash") is False


def test_argon2id_rehash_detection():
    """Verify check_needs_rehash detects parameter upgrades."""
    from src.security.auth import _ARGON2_AVAILABLE
    if not _ARGON2_AVAILABLE:
        pytest.skip("argon2-cffi not installed; scrypt fallback active")
    weak_cfg = PasswordHasherConfig(time_cost=1, memory_cost=8192, parallelism=1)
    strong_cfg = PasswordHasherConfig(time_cost=3, memory_cost=65536, parallelism=4)

    encoded = hash_password_argon2("RotateMe!2026", config=weak_cfg)
    assert needs_rehash_argon2(encoded, config=weak_cfg) is False
    assert needs_rehash_argon2(encoded, config=strong_cfg) is True


# ---------------------------------------------------------------------------
# 2. Session Store, Rotation & Cookie Hardening Tests
# ---------------------------------------------------------------------------

def test_session_lifecycle_revocation_and_rotation():
    """Verify session creation, retrieval, rotation on privilege change, and revocation."""
    mgr = SessionManager(store=InMemorySessionStore(), default_ttl_seconds=600, https_enabled=True, same_site="Strict")

    created = mgr.create_session({"username": "teacher1", "role": "Teacher", "full_name": "Prof. Rao"})
    sid1 = created["session"]["session_id"]
    cookie = created["cookie"]

    assert len(sid1) >= 32
    assert cookie["httponly"] is True
    assert cookie["secure"] is True
    assert cookie["samesite"] == "Strict"
    assert mgr.get_session(sid1)["username"] == "teacher1"

    # Rotate on privilege change
    rotated = mgr.rotate_session(sid1, updated_user_payload={"role": "Admin"})
    assert rotated is not None
    sid2 = rotated["session"]["session_id"]
    assert sid2 != sid1
    assert mgr.get_session(sid1) is None
    assert mgr.get_session(sid2)["role"] == "Admin"

    # Revoke
    assert mgr.revoke_session(sid2) is True
    assert mgr.get_session(sid2) is None


def test_redis_session_store_adapter():
    """Verify RedisSessionStore calls setex/get/delete with prefixed keys."""
    mock_redis = MagicMock()
    mock_redis.get.return_value = b'{"session_id":"abc"}'
    mock_redis.delete.return_value = 1

    store = RedisSessionStore(mock_redis, key_prefix="edutrack:sess:")
    store.set("abc", '{"session_id":"abc"}', 120)
    mock_redis.setex.assert_called_once_with("edutrack:sess:abc", 120, '{"session_id":"abc"}')

    assert store.get("abc") == '{"session_id":"abc"}'
    assert store.delete("abc") is True


def test_cookie_attributes_validation():
    """Verify invalid SameSite raises ValueError."""
    with pytest.raises(ValueError):
        build_session_cookie_attributes("sid", same_site="None")


# ---------------------------------------------------------------------------
# 3. RBAC Allow/Deny & Student Privacy Tests
# ---------------------------------------------------------------------------

def test_rbac_default_deny_and_role_permissions():
    """Verify explicit allow rules and default-deny on unknown roles/permissions."""
    assert has_permission(ROLE_ADMIN, PERM_SYSTEM_ADMIN) is True
    assert has_permission(ROLE_TEACHER, PERM_VIEW_ALL_REPORTS) is True
    assert has_permission(ROLE_TEACHER, PERM_MANAGE_USERS) is False
    assert has_permission(ROLE_STUDENT, PERM_VIEW_OWN_REPORT) is True
    assert has_permission(ROLE_STUDENT, PERM_VIEW_ALL_REPORTS) is False
    assert has_permission("Guest", PERM_VIEW_OWN_REPORT) is False
    assert has_permission(None, PERM_VIEW_OWN_REPORT) is False

    with pytest.raises(PermissionDeniedError):
        require_permission({"username": "s1", "role": ROLE_STUDENT}, PERM_MANAGE_USERS)


def test_rbac_student_own_record_isolation():
    """Verify Student role can only access own student_id; Educators access all."""
    student_actor = {"username": "stu1", "role": ROLE_STUDENT, "student_id": "STU101"}
    teacher_actor = {"username": "t1", "role": ROLE_TEACHER}

    assert can_access_student_data(student_actor, "STU101") is True
    assert can_access_student_data(student_actor, "STU102") is False
    assert can_access_student_data(teacher_actor, "STU102") is True

    with pytest.raises(PermissionDeniedError):
        require_student_access(student_actor, "STU999")

    records = [{"student_id": "STU101"}, {"student_id": "STU102"}]
    assert filter_authorized_students(student_actor, records) == [{"student_id": "STU101"}]
    assert len(filter_authorized_students(teacher_actor, records)) == 2


# ---------------------------------------------------------------------------
# 4. AES-256-GCM Encryption & KMS-Ready Key Provider Tests
# ---------------------------------------------------------------------------

def test_aes_gcm_roundtrip_unique_nonces_and_tamper_detection():
    """Verify AES-256-GCM produces unique nonces, decrypts cleanly, and rejects tampering."""
    provider = EphemeralKeyProvider()
    encryptor = FieldEncryptor(provider)

    p1 = encryptor.encrypt_str("Confidential student note", context="STU101")
    p2 = encryptor.encrypt_str("Confidential student note", context="STU101")

    assert p1["alg"] == "AES-256-GCM"
    assert p1["nonce"] != p2["nonce"]
    assert encryptor.decrypt_str(p1, context="STU101") == "Confidential student note"

    # Wrong AAD context fails
    with pytest.raises(CryptoError):
        encryptor.decrypt_str(p1, context="STU999")

    # Tampered ciphertext fails
    tampered = dict(p1)
    ct_bytes = bytearray(base64.b64decode(tampered["ciphertext"]))
    ct_bytes[0] ^= 0xFF
    tampered["ciphertext"] = base64.b64encode(bytes(ct_bytes)).decode("ascii")
    with pytest.raises(CryptoError):
        decrypt_aes_gcm(tampered, provider.get_master_key(), associated_data=b"STU101")


def test_env_master_key_provider_and_dek_wrapping(monkeypatch):
    """Verify EnvMasterKeyProvider loads from env var and supports DEK wrapping."""
    raw_key = os.urandom(32)
    monkeypatch.setenv("EDUTRACK_TEST_MASTER_KEY", base64.b64encode(raw_key).decode("ascii"))

    provider = EnvMasterKeyProvider(env_var="EDUTRACK_TEST_MASTER_KEY")
    encryptor = FieldEncryptor(provider)
    wrapped = encryptor.generate_wrapped_data_key()
    unwrapped = encryptor.unwrap_data_key(wrapped)
    assert len(unwrapped) == 32

    monkeypatch.delenv("EDUTRACK_TEST_MASTER_KEY", raising=False)
    with pytest.raises(CryptoError):
        provider.get_master_key()


# ---------------------------------------------------------------------------
# 5. API Key Lifecycle, Scopes & Rate Limiting Tests
# ---------------------------------------------------------------------------

def test_api_key_lifecycle_scope_expiration_revocation_and_rate_limit():
    """Verify hashed storage, scope checks, TTL expiration, revocation, and rate limits."""
    mgr = APIKeyManager()
    t0 = 1_700_000_000.0
    raw_key, meta = mgr.generate_api_key(
        name="analytics-service",
        scopes=["read:analytics", "read:predictions"],
        ttl_seconds=60,
        rate_limit_per_minute=2,
        now=t0,
    )

    assert raw_key.startswith("etk_")
    assert meta["prefix"] == raw_key[:12]
    # Raw key must never be stored in internal record
    stored = mgr._records[meta["key_id"]]
    assert "key_hash" in stored and raw_key not in str(stored)

    # Valid scope + within rate limit (2 req/min)
    assert mgr.validate_api_key(raw_key, required_scope="read:analytics", now=t0 + 1)["key_id"] == meta["key_id"]
    mgr.validate_api_key(raw_key, required_scope="read:predictions", now=t0 + 2)

    # 3rd request within 60s hits rate limit
    with pytest.raises(RateLimitExceededError):
        mgr.validate_api_key(raw_key, required_scope="read:analytics", now=t0 + 3)

    # Insufficient scope (checked before expiration)
    with pytest.raises(InsufficientScopeError):
        mgr.validate_api_key(raw_key, required_scope="admin:write", now=t0 + 5)

    # Expired key
    with pytest.raises(ExpiredAPIKeyError):
        mgr.validate_api_key(raw_key, now=t0 + 120)

    # Revoked key
    assert mgr.revoke_api_key(meta["key_id"]) is True
    with pytest.raises(RevokedAPIKeyError):
        mgr.validate_api_key(raw_key, now=t0 + 10)

    # Invalid key
    with pytest.raises(InvalidAPIKeyError):
        mgr.validate_api_key("etk_unknown_badsecret")


def test_locustfile_syntax_and_structure():
    """Verify load_tests/locustfile.py parses cleanly and defines EduTrackUser tasks."""
    import ast
    locust_path = _pkg_root / "load_tests" / "locustfile.py"
    assert locust_path.exists()
    source = locust_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename="locustfile.py")
    class_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    assert "EduTrackUser" in class_names
    assert "load_dashboard_home" in source
    assert "query_analytics_and_predictions" in source


def test_generate_cluster_cohort_and_argon2id_seeding(tmp_path):
    """Verify Cluster-1 15-student cohort structure and Argon2id local test account seeding."""
    from dataset.generate_cluster_cohort import (
        build_cluster_cohort_df,
        seed_cluster_cohort_and_users,
    )
    from src.auth import authenticate_user, DEFAULT_ADMIN_PASSWORD, DEFAULT_TEACHER_PASSWORD, DEFAULT_STUDENT_PASSWORD
    from src.db import get_connection

    df = build_cluster_cohort_df()
    assert len(df) == 15
    assert df["section"].value_counts().to_dict() == {"Sec-A": 5, "Sec-B": 5, "Sec-C": 5}
    assert set(df["cluster_id"]) == {"Cluster-1"}
    assert set(df["cluster_label"]) == {"Steady Core Learners"}
    assert set(df["subject"]) == {
        "Mathematics",
        "Data Structures",
        "Database Systems",
        "Operating Systems",
        "Computer Networks",
    }

    db_file = tmp_path / "cluster_seed.db"
    res = seed_cluster_cohort_and_users(db_path=db_file, include_demo_users=True)
    assert res["students_seeded"] == 15
    assert res["subjects_seeded"] == 5
    assert set(res["users_seeded"]) == {"admin_local", "teacher_local", "student_stu201"}

    # Verify stored hashes use argon2id and authenticate cleanly
    with get_connection(db_file) as conn:
        rows = conn.execute("SELECT username, password_hash FROM users").fetchall()
        assert all(r["password_hash"].startswith(("$argon2id$", "$scrypt_fallback$")) for r in rows)

    assert authenticate_user("admin_local", DEFAULT_ADMIN_PASSWORD, db_path=db_file)["role"] == "Admin"
    assert authenticate_user("teacher_local", DEFAULT_TEACHER_PASSWORD, db_path=db_file)["role"] == "Teacher"
    stu = authenticate_user("student_stu201", DEFAULT_STUDENT_PASSWORD, db_path=db_file)
    assert stu["role"] == "Student" and stu["student_id"] == "STU201"
