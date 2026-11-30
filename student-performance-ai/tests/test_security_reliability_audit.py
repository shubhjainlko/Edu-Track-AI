"""Deep security, reliability, rate-limit, and input-validation audit tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.academic_manager import ValidationError, upsert_faculty_exam_marks
from src.auth import create_user, get_user_credential_security_summary, list_users
from src.db import _translate_sql_for_sa, get_connection, init_db, list_audit_logs, rows_to_dicts
from src.integrations.gemini_client import clear_gemini_cache, generate_assistant_reply
from src.security.rbac import (
    PERM_MANAGE_USERS,
    PERM_SYSTEM_ADMIN,
    PermissionDeniedError,
    require_permission,
    require_student_access,
)
from src.security.sanitization import sanitize_csv_cell, validate_uploaded_csv
from ui.pages.login import (
    _audit_auth_event,
    clear_login_lockout,
    record_failed_login_attempt,
)
from ui.styles import render_hero_banner


def test_audit_401_403_rbac_and_auth_audit_logging(tmp_path: Path) -> None:
    """Verify 401/403 RBAC denials and safe audit logging without storing secrets."""
    db_file = tmp_path / "audit_rbac.db"
    init_db(db_file)

    with pytest.raises(PermissionDeniedError):
        require_permission("Student", PERM_MANAGE_USERS)
    with pytest.raises(PermissionDeniedError):
        require_permission(None, PERM_SYSTEM_ADMIN)
    with pytest.raises(PermissionDeniedError):
        require_student_access({"role": "Student", "student_id": "STU101"}, "STU202")

    create_user(
        "rbac_student",
        "StudentSecret#1",
        "Student",
        "RBAC Student",
        student_id="STU101",
        db_path=db_file,
        actor_role="Admin",
        use_argon2=True,
    )
    with pytest.raises(PermissionError):
        list_users(db_path=db_file, actor_role="Student")
    with pytest.raises(PermissionError):
        get_user_credential_security_summary(actor_role="Teacher", db_path=db_file)

    _audit_auth_event("Login Failed", actor="rbac_student", target="Admin", db_path=db_file)
    _audit_auth_event("Unauthorized Role Login Attempt", actor="rbac_student", target="Student->Admin", db_path=db_file, actor_role="Student")
    logs = list_audit_logs(db_path=db_file)
    assert any(l["action"] == "Login Failed" and l["actor_username"] == "rbac_student" for l in logs)
    assert any(l["action"] == "Unauthorized Role Login Attempt" for l in logs)
    assert all("StudentSecret#1" not in str(l) for l in logs)


def test_audit_429_throttling_and_gemini_rate_limit_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 3-attempt login throttling (180s) and Gemini 429 rate-limit fallback."""
    state: dict = {}
    clear_login_lockout(state, "throttle_user")
    t0 = 2_000_000.0
    assert record_failed_login_attempt(state, "throttle_user", now_ts=t0)[0] is False
    assert record_failed_login_attempt(state, "throttle_user", now_ts=t0 + 1)[0] is False
    locked, rem_tries, lock_secs = record_failed_login_attempt(state, "throttle_user", now_ts=t0 + 2)
    assert (locked, rem_tries, lock_secs) == (True, 0, 180.0)
    clear_login_lockout(state, "throttle_user")

    clear_gemini_cache()
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key-for-429-check")

    def _rate_limited_factory(_api_key: str):
        class _Models:
            def generate_content(self, **_kwargs):
                raise RuntimeError("429 ResourceExhausted: Quota exceeded")

        class _Client:
            models = _Models()

        return _Client()

    res = generate_assistant_reply(
        prompt="Explain attendance trend",
        system_instruction="Be concise.",
        client_factory=_rate_limited_factory,
    )
    assert res["ok"] is False
    assert res.get("rate_limited") is True
    assert "429" in res["text"]


def test_audit_500_cross_dialect_db_and_400_422_input_validation(tmp_path: Path) -> None:
    """Verify cross-dialect DB helpers, 400/422 bounds, CSV formula safety, and XSS escaping."""
    pg_sql, pg_params = _translate_sql_for_sa(
        "INSERT OR IGNORE INTO users (username, role) VALUES (?, ?)",
        ("alice", "Student"),
        dialect="postgresql",
    )
    assert "ON CONFLICT DO NOTHING" in pg_sql
    assert pg_params == {"p_0": "alice", "p_1": "Student"}

    db_file = tmp_path / "audit_500_422.db"
    init_db(db_file)
    with get_connection(db_file) as conn:
        with pytest.raises(TypeError):
            rows_to_dicts(conn)

    with pytest.raises(ValidationError):
        upsert_faculty_exam_marks("STU999", "CS401", "Mid-Sem", 105.0, 100.0, db_path=db_file)
    with pytest.raises(ValidationError):
        upsert_faculty_exam_marks("STU999", "CS401", "Mid-Sem", -1.0, 100.0, db_path=db_file)

    assert sanitize_csv_cell("=cmd|'/C calc'!A0") == "'=cmd|'/C calc'!A0"
    assert sanitize_csv_cell("+SUM(A1:A2)") == "'+SUM(A1:A2)"
    with pytest.raises(ValueError):
        validate_uploaded_csv("evil.exe", b"not-a-csv")

    from ui.components.primitives import status_chip

    chip_html = status_chip("<img src=x onerror=alert(1)>", variant="info")
    assert "<img" not in chip_html
    assert "&lt;img" in chip_html
