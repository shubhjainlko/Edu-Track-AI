"""
tests/test_auth_verification.py - End-to-End Authentication & Authorization Verification Suite.

Validates:
1. Argon2id password hashing, valid/invalid/tampered verification, and parameter rehash detection.
2. Session creation, lookup, TTL expiration, login/privilege rotation, logout, and Redis revocation.
3. Cookie attributes (HttpOnly, Secure, SameSite) across HTTPS/HTTP and Strict/Lax modes.
4. RBAC allow/deny rules for Admin, Teacher, and Student across read/write/update/delete/export.
5. Default-deny behavior for unauthenticated actors, unknown roles, and missing permissions.
6. Student-data isolation (Student A cannot read/modify Student B; non-admins blocked from admin actions).
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional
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
    PERM_MANAGE_DATABASE,
    PERM_MANAGE_STUDENTS,
    PERM_MANAGE_ACADEMICS,
    PERM_VIEW_COHORT_ANALYTICS,
    PERM_VIEW_ALL_REPORTS,
    PERM_EXPORT_REPORTS,
    PERM_VIEW_OWN_REPORT,
    PERM_VIEW_OWN_DIAGNOSTICS,
    PERM_MANAGE_INTERVENTIONS,
    PermissionDeniedError,
    has_permission,
    require_permission,
    can_access_student_data,
    require_student_access,
    filter_authorized_students,
)
from src.auth import (
    create_user,
    authenticate_user,
    has_permission as legacy_has_permission,
    can_access_student_data as legacy_can_access_student_data,
    filter_students_for_user,
)
from src.db import init_db


class _FakeRedisClient:
    """Minimal in-memory Redis test double implementing setex, get, and delete."""

    def __init__(self) -> None:
        self._kv: Dict[str, tuple[bytes, float]] = {}

    def setex(self, name: str, time_sec: int, value: str) -> bool:
        self._kv[name] = (value.encode("utf-8"), time.time() + time_sec)
        return True

    def get(self, name: str) -> Optional[bytes]:
        entry = self._kv.get(name)
        if not entry:
            return None
        val, exp = entry
        if time.time() >= exp:
            self._kv.pop(name, None)
            return None
        return val

    def delete(self, *names: str) -> int:
        count = 0
        for n in names:
            if self._kv.pop(n, None) is not None:
                count += 1
        return count


# =============================================================================
# 1. ARGON2ID PASSWORD SECURITY VERIFICATION
# =============================================================================

def test_argon2id_hashing_verification_and_tamper_rejection():
    """Verify valid password passes, wrong/tampered passwords fail, and salt is unique."""
    password = "EduTrack#Verified2026!"
    h1 = hash_password_argon2(password)
    h2 = hash_password_argon2(password)

    assert h1.startswith(("$argon2id$", "$scrypt_fallback$"))
    assert h1 != h2  # Unique random salts
    assert verify_password_argon2(password, h1) is True
    assert verify_password_argon2(password + "x", h1) is False
    assert verify_password_argon2("", h1) is False

    # Tampered hash payload must be rejected cleanly without raising
    tampered = h1[:-4] + ("AAAA" if not h1.endswith("AAAA") else "BBBB")
    assert verify_password_argon2(password, tampered) is False


def test_argon2id_rehash_detection_on_parameter_upgrade():
    """Verify check_needs_rehash flags hashes produced with weaker parameters."""
    from src.security.auth import _ARGON2_AVAILABLE
    if not _ARGON2_AVAILABLE:
        pytest.skip("argon2-cffi not installed; scrypt fallback active")
    old_cfg = PasswordHasherConfig(time_cost=1, memory_cost=8192, parallelism=1)
    new_cfg = PasswordHasherConfig(time_cost=3, memory_cost=65536, parallelism=4)

    legacy_hash = hash_password_argon2("RotatePass!99", config=old_cfg)
    assert needs_rehash_argon2(legacy_hash, config=old_cfg) is False
    assert needs_rehash_argon2(legacy_hash, config=new_cfg) is True
    assert needs_rehash_argon2("corrupt-hash", config=new_cfg) is True


# =============================================================================
# 2. SESSION LIFECYCLE, TTL EXPIRATION, ROTATION & REDIS REVOCATION
# =============================================================================

def test_session_creation_lookup_ttl_expiration_and_revocation(monkeypatch):
    """Verify session lifecycle with TTL expiration and explicit logout revocation."""
    fake_now = [1_700_000_000.0]
    monkeypatch.setattr(time, "time", lambda: fake_now[0])

    redis_double = _FakeRedisClient()
    store = RedisSessionStore(redis_double, key_prefix="edutrack:sess:")
    mgr = SessionManager(store=store, default_ttl_seconds=60, https_enabled=True, same_site="Lax")

    # Create session (login)
    res = mgr.create_session({"username": "prof_rao", "role": ROLE_TEACHER, "full_name": "Prof. Rao"})
    sid = res["session"]["session_id"]
    assert len(sid) >= 32
    assert mgr.get_session(sid)["username"] == "prof_rao"

    # Advance 30s -> still active
    fake_now[0] += 30.0
    assert mgr.get_session(sid) is not None

    # Advance past 60s TTL -> expired
    fake_now[0] += 31.0
    assert mgr.get_session(sid) is None

    # Create new session and explicitly revoke (logout)
    res2 = mgr.create_session({"username": "prof_rao", "role": ROLE_TEACHER, "full_name": "Prof. Rao"})
    sid2 = res2["session"]["session_id"]
    assert mgr.get_session(sid2) is not None
    assert mgr.revoke_session(sid2) is True
    assert mgr.get_session(sid2) is None


def test_session_rotation_on_login_and_privilege_change():
    """Verify rotating a session issues a brand-new ID and invalidates the old ID."""
    mgr = SessionManager(store=RedisSessionStore(_FakeRedisClient()), default_ttl_seconds=300)
    initial = mgr.create_session({"username": "user1", "role": ROLE_TEACHER, "full_name": "User One"})
    old_sid = initial["session"]["session_id"]

    rotated = mgr.rotate_session(old_sid, updated_user_payload={"role": ROLE_ADMIN})
    assert rotated is not None
    new_sid = rotated["session"]["session_id"]

    assert new_sid != old_sid
    assert mgr.get_session(old_sid) is None
    assert mgr.get_session(new_sid)["role"] == ROLE_ADMIN


def test_session_cookie_security_flags():
    """Verify HttpOnly, Secure, and SameSite flags on generated cookie configs."""
    https_cookie = build_session_cookie_attributes("sid123", ttl_seconds=1800, https_enabled=True, same_site="Strict")
    assert https_cookie["httponly"] is True
    assert https_cookie["secure"] is True
    assert https_cookie["samesite"] == "Strict"
    assert https_cookie["max_age"] == 1800
    assert https_cookie["path"] == "/"

    http_dev_cookie = build_session_cookie_attributes("sid123", ttl_seconds=1800, https_enabled=False, same_site="Lax")
    assert http_dev_cookie["httponly"] is True
    assert http_dev_cookie["secure"] is False
    assert http_dev_cookie["samesite"] == "Lax"

    with pytest.raises(ValueError):
        build_session_cookie_attributes("sid123", same_site="None")


# =============================================================================
# 3. RBAC MATRIX, DEFAULT-DENY & BYPASS RESISTANCE
# =============================================================================

def test_rbac_matrix_across_crud_and_report_export():
    """Verify explicit permissions for Admin, Teacher, and Student roles."""
    # Admin: full access
    for perm in (
        PERM_SYSTEM_ADMIN,
        PERM_MANAGE_USERS,
        PERM_MANAGE_DATABASE,
        PERM_MANAGE_STUDENTS,
        PERM_MANAGE_ACADEMICS,
        PERM_VIEW_COHORT_ANALYTICS,
        PERM_VIEW_ALL_REPORTS,
        PERM_EXPORT_REPORTS,
        PERM_MANAGE_INTERVENTIONS,
    ):
        assert has_permission(ROLE_ADMIN, perm) is True

    # Teacher: cohort analytics, CRUD students/academics, export reports, but NOT admin-only actions
    for perm in (
        PERM_MANAGE_STUDENTS,
        PERM_MANAGE_ACADEMICS,
        PERM_VIEW_COHORT_ANALYTICS,
        PERM_VIEW_ALL_REPORTS,
        PERM_EXPORT_REPORTS,
        PERM_MANAGE_INTERVENTIONS,
    ):
        assert has_permission(ROLE_TEACHER, perm) is True

    for admin_only in (PERM_SYSTEM_ADMIN, PERM_MANAGE_USERS, PERM_MANAGE_DATABASE):
        assert has_permission(ROLE_TEACHER, admin_only) is False
        assert has_permission(ROLE_STUDENT, admin_only) is False

    # Student: own report/diagnostics only; no cohort CRUD or exports
    assert has_permission(ROLE_STUDENT, PERM_VIEW_OWN_REPORT) is True
    assert has_permission(ROLE_STUDENT, PERM_VIEW_OWN_DIAGNOSTICS) is True
    for forbidden in (
        PERM_MANAGE_STUDENTS,
        PERM_MANAGE_ACADEMICS,
        PERM_VIEW_ALL_REPORTS,
        PERM_EXPORT_REPORTS,
        PERM_VIEW_COHORT_ANALYTICS,
    ):
        assert has_permission(ROLE_STUDENT, forbidden) is False


def test_default_deny_unauthenticated_and_unknown_roles():
    """Verify default-deny behavior for None, empty actor, unknown roles, and unknown permissions."""
    for bad_actor in (None, {}, {"username": "anon"}, {"username": "x", "role": "SuperAdmin"}, {"username": "x", "role": ""}):
        with pytest.raises(PermissionDeniedError):
            require_permission(bad_actor, PERM_VIEW_OWN_REPORT)
        assert can_access_student_data(bad_actor, "STU1001") is False

    assert has_permission("UnknownRole", PERM_VIEW_OWN_REPORT) is False
    assert has_permission(ROLE_ADMIN, "nonexistent_permission") is False
    assert legacy_has_permission("UnknownRole", PERM_VIEW_OWN_REPORT) is False


def test_student_data_isolation_and_cross_record_bypass_prevention(tmp_path):
    """Verify Student A cannot read or filter Student B's records across both RBAC and DB auth."""
    student_a = {"username": "stu_a", "role": ROLE_STUDENT, "student_id": "STU101"}
    student_b = {"username": "stu_b", "role": ROLE_STUDENT, "student_id": "STU102"}
    teacher = {"username": "teacher1", "role": ROLE_TEACHER}

    # Own record allowed; cross-student denied
    assert can_access_student_data(student_a, "STU101") is True
    assert can_access_student_data(student_a, "STU102") is False
    assert legacy_can_access_student_data(student_a["role"], student_a["student_id"], "STU102") is False

    with pytest.raises(PermissionDeniedError):
        require_student_access(student_a, "STU102")

    with pytest.raises(PermissionDeniedError):
        require_student_access(student_b, "STU101")

    # Filtering records restricts Student A strictly to STU101
    cohort = [
        {"student_id": "STU101", "name": "Ananya Rao"},
        {"student_id": "STU102", "name": "Rohan Verma"},
        {"student_id": "STU103", "name": "Meera Nair"},
    ]
    assert filter_authorized_students(student_a, cohort) == [{"student_id": "STU101", "name": "Ananya Rao"}]
    assert filter_students_for_user(cohort, student_a["role"], student_a["student_id"]) == [{"student_id": "STU101", "name": "Ananya Rao"}]
    assert len(filter_authorized_students(teacher, cohort)) == 3

    # End-to-end DB user login + non-admin guard
    db_file = tmp_path / "auth_e2e.db"
    init_db(db_file)
    create_user("ananya", "Pass!1234", ROLE_STUDENT, "Ananya Rao", student_id="STU101", db_path=db_file)
    authed = authenticate_user("ananya", "Pass!1234", db_path=db_file)
    assert authed is not None
    assert authed["role"] == ROLE_STUDENT
    with pytest.raises(PermissionDeniedError):
        require_permission(authed, PERM_MANAGE_USERS)
