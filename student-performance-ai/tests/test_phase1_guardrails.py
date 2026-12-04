"""Phase 1 (Access, Security & Data Guardrails) pytest suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.auth import create_user
from src.db import init_db, list_audit_logs, log_audit_event
from src.security.auth import InMemorySessionStore, SessionManager, hash_password_argon2, verify_password_argon2
from src.security.rate_limit import SlidingWindowRateLimiter
from src.security.rbac import (
    PermissionDeniedError,
    filter_rows_by_rls,
    require_admin_role,
)
from src.security.sanitization import (
    escape_html_text,
    sanitize_csv_cell,
    validate_attendance_input,
    validate_login_inputs,
    validate_marks_input,
    validate_uploaded_csv,
)


def test_phase1_login_logout_session_reset_and_audit(tmp_path: Path) -> None:
    """Verify Argon2id login, session creation/revocation on logout, and audit logging."""
    db_file = tmp_path / "phase1_auth.db"
    init_db(db_file)
    user = create_user(
        "p1_student",
        "StrongPass#2026",
        "Student",
        "Phase One Student",
        student_id="STU501",
        db_path=db_file,
        actor_role="Admin",
        use_argon2=True,
    )

    encoded = hash_password_argon2("StrongPass#2026")
    assert encoded.startswith(("$argon2id$", "$scrypt_fallback$"))
    assert verify_password_argon2("StrongPass#2026", encoded) is True
    assert verify_password_argon2("WrongPass!", encoded) is False

    mgr = SessionManager(store=InMemorySessionStore(), default_ttl_seconds=3600)
    created = mgr.create_session(user)
    sid = created["session"]["session_id"]
    assert mgr.get_session(sid) is not None

    log_audit_event("p1_student", "Student", "Login Success", target="Student", db_path=db_file)
    mgr.revoke_session(sid)
    assert mgr.get_session(sid) is None
    log_audit_event("p1_student", "Student", "Logout", target="Session", db_path=db_file)

    logs = list_audit_logs(db_path=db_file)
    actions = {l["action"] for l in logs}
    assert {"Login Success", "Logout"}.issubset(actions)
    assert all("StrongPass#2026" not in str(l) for l in logs)


def test_phase1_form_validation_and_sanitization() -> None:
    """Verify login, marks, attendance, CSV upload, formula neutralization, and HTML escaping."""
    with pytest.raises(ValueError):
        validate_login_inputs("ab", "pass")
    with pytest.raises(ValueError):
        validate_login_inputs("valid_user", "")
    assert validate_login_inputs("  user@edu.in ", "secret") == ("user@edu.in", "secret")

    assert validate_marks_input(85, 100) == (85.0, 100.0)
    with pytest.raises(ValueError):
        validate_marks_input(-1, 100)
    with pytest.raises(ValueError):
        validate_marks_input(101, 100)
    with pytest.raises(ValueError):
        validate_marks_input(10, 0)

    assert validate_attendance_input(92.5) == 92.5
    with pytest.raises(ValueError):
        validate_attendance_input(-5)
    with pytest.raises(ValueError):
        validate_attendance_input(105)

    for prefix_payload in ("=1+1", "+cmd", "-2+3", "@SUM(A1)", "\tcalc", "\rcmd"):
        assert str(sanitize_csv_cell(prefix_payload)).startswith("'")

    with pytest.raises(ValueError):
        validate_uploaded_csv("payload.txt", b"a,b\n1,2\n")

    assert escape_html_text('<script>alert("x")</script>') == "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"


def test_phase1_rate_limiting_429_throttling() -> None:
    """Verify sliding-window rate limiter enforces 429 throttling and resets after window."""
    limiter = SlidingWindowRateLimiter()
    t0 = 10_000.0

    d1 = limiter.check("login:alice", max_calls=3, window_seconds=60.0, now_ts=t0)
    d2 = limiter.check("login:alice", max_calls=3, window_seconds=60.0, now_ts=t0 + 1)
    d3 = limiter.check("login:alice", max_calls=3, window_seconds=60.0, now_ts=t0 + 2)
    assert (d1.allowed, d2.allowed, d3.allowed) == (True, True, True)
    assert d3.remaining == 0

    d4 = limiter.check("login:alice", max_calls=3, window_seconds=60.0, now_ts=t0 + 3)
    assert d4.allowed is False
    assert "429" in d4.message
    assert d4.retry_after_seconds >= 50.0

    # Window expires cleanly after 60s
    d5 = limiter.check("login:alice", max_calls=3, window_seconds=60.0, now_ts=t0 + 61.0)
    assert d5.allowed is True


def test_phase1_row_level_security_scoping() -> None:
    """Verify RLS isolation across Student, Faculty/Teacher, Admin, and unauthenticated actors."""
    rows = [
        {"student_id": "STU101", "section": "Sec-A", "subject_code": "CS401", "marks": 88},
        {"student_id": "STU102", "section": "Sec-A", "subject_code": "CS402", "marks": 74},
        {"student_id": "STU201", "section": "Sec-B", "subject_code": "CS401", "marks": 65},
    ]

    # Unauthenticated -> empty (default-deny)
    assert filter_rows_by_rls(None, rows) == []

    # Student -> strictly own student_id
    stu_rows = filter_rows_by_rls({"role": "Student", "student_id": "STU101"}, rows)
    assert [r["student_id"] for r in stu_rows] == ["STU101"]

    # Teacher scoped to Sec-A and CS401 -> only STU101
    fac_scoped = filter_rows_by_rls(
        {"role": "Teacher", "assigned_sections": ["Sec-A"], "assigned_subjects": ["CS401"]},
        rows,
    )
    assert [r["student_id"] for r in fac_scoped] == ["STU101"]

    # Admin -> all rows and passes require_admin_role
    admin_actor = {"role": "Admin"}
    assert len(filter_rows_by_rls(admin_actor, rows)) == 3
    require_admin_role(admin_actor)

    with pytest.raises(PermissionDeniedError):
        require_admin_role({"role": "Teacher"})
    with pytest.raises(PermissionDeniedError):
        require_admin_role({"role": "Student", "student_id": "STU101"})
