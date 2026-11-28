"""Security & RBAC verification tests: role enforcement, XSS escaping, CSV formula neutralization, and upload validation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.auth import filter_students_for_user
from src.reports import export_report_to_csv
from src.security.rbac import (
    PERM_MANAGE_USERS,
    PERM_SYSTEM_ADMIN,
    PERM_VIEW_COHORT_ANALYTICS,
    PERM_VIEW_OWN_DIAGNOSTICS,
    PermissionDeniedError,
    can_access_student_data,
    require_permission,
    require_student_access,
)
from src.security.sanitization import (
    sanitize_csv_cell,
    sanitize_dataframe_for_csv,
    validate_uploaded_csv,
)
from ui.styles import render_risk_badge


def test_rbac_blocks_unauthorized_role_and_cross_student_access() -> None:
    """Students cannot access admin/faculty permissions or other students' records."""
    student_actor = {"username": "aarav@edutrack.local", "role": "Student", "student_id": "STU201"}
    teacher_actor = {"username": "teacher@edutrack.local", "role": "Teacher"}
    unknown_actor = {"username": "anon", "role": "Guest"}

    with pytest.raises(PermissionDeniedError):
        require_permission(student_actor, PERM_SYSTEM_ADMIN)
    with pytest.raises(PermissionDeniedError):
        require_permission(student_actor, PERM_VIEW_COHORT_ANALYTICS)
    with pytest.raises(PermissionDeniedError):
        require_permission(teacher_actor, PERM_MANAGE_USERS)
    with pytest.raises(PermissionDeniedError):
        require_permission(unknown_actor, PERM_VIEW_OWN_DIAGNOSTICS)

    # Own record allowed, other student blocked
    require_student_access(student_actor, "STU201")
    assert can_access_student_data(student_actor, "STU201") is True
    assert can_access_student_data(student_actor, "STU216") is False
    with pytest.raises(PermissionDeniedError):
        require_student_access(student_actor, "STU216")

    # filter_students_for_user strips other students for Student role
    cohort = [
        {"student_id": "STU201", "name": "Aarav"},
        {"student_id": "STU216", "name": "Ishaan"},
    ]
    filtered = filter_students_for_user(cohort, "Student", "STU201")
    assert len(filtered) == 1
    assert filtered[0]["student_id"] == "STU201"


def test_app_enforces_st_stop_gate_and_server_side_rbac() -> None:
    """Verify app.py calls st.stop() when logged out and enforces RBAC server-side."""
    source = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    assert 'if st.session_state.get("logged_in_user") is None:' in source
    assert "st.stop()" in source
    assert "require_permission(auth_user, PERM_VIEW_COHORT_ANALYTICS)" in source
    assert "require_student_access(auth_user, active_student_id)" in source
    assert "require_permission(auth_user, PERM_SYSTEM_ADMIN)" in source


def test_xss_payloads_are_html_escaped() -> None:
    """Dynamic strings rendered into HTML badges must escape tags and quotes."""
    payload = '<script>alert("xss")</script>'
    badge_html = render_risk_badge(payload)
    assert "<script>" not in badge_html
    assert "&lt;script&gt;" in badge_html


def test_csv_formula_injection_neutralized(tmp_path: Path) -> None:
    """Spreadsheet formula payloads (=, +, -, @, tab, CR) are prefixed with a single quote."""
    assert sanitize_csv_cell("=CMD|' /C calc'!A0") == "'=CMD|' /C calc'!A0"
    assert sanitize_csv_cell("+SUM(A1:A2)") == "'+SUM(A1:A2)"
    assert sanitize_csv_cell("-1+1") == "'-1+1"
    assert sanitize_csv_cell("@SUM(1,2)") == "'@SUM(1,2)"
    assert sanitize_csv_cell("\t=1+1") == "'\t=1+1"
    assert sanitize_csv_cell("\r=1+1") == "'\r=1+1"
    # Numeric values remain numeric
    assert sanitize_csv_cell(-42.5) == -42.5
    assert sanitize_csv_cell("Aarav Sharma") == "Aarav Sharma"

    df = pd.DataFrame([{"student_id": "STU999", "name": "=HYPERLINK(\"http://evil\")", "score": 85.0}])
    safe_df = sanitize_dataframe_for_csv(df)
    assert safe_df.iloc[0]["name"].startswith("'=")

    out_csv = tmp_path / "safe_export.csv"
    export_report_to_csv(df, out_csv)
    written = out_csv.read_text(encoding="utf-8")
    assert "'=HYPERLINK" in written


def test_validate_uploaded_csv_checks() -> None:
    """Uploaded CSV validator enforces extension, size, required columns, and numeric bounds."""
    with pytest.raises(ValueError, match="extension"):
        validate_uploaded_csv("students.xlsx", b"a,b\n1,2\n")

    with pytest.raises(ValueError, match="empty"):
        validate_uploaded_csv("students.csv", b"")

    with pytest.raises(ValueError, match="maximum allowed size"):
        validate_uploaded_csv("students.csv", b"a,b\n1,2\n", max_bytes=5)

    with pytest.raises(ValueError, match="missing required columns"):
        validate_uploaded_csv("students.csv", b"student_id,name\nSTU1,Aarav\n", required_columns=["student_id", "attendance_pct"])

    with pytest.raises(ValueError, match="outside allowed range"):
        validate_uploaded_csv(
            "students.csv",
            b"student_id,attendance_pct\nSTU1,150.0\n",
            required_columns=["student_id", "attendance_pct"],
            numeric_bounds={"attendance_pct": (0.0, 100.0)},
        )

    valid_df = validate_uploaded_csv(
        "students.csv",
        b"student_id,attendance_pct\nSTU1,88.5\n",
        required_columns=["student_id", "attendance_pct"],
        numeric_bounds={"attendance_pct": (0.0, 100.0)},
    )
    assert len(valid_df) == 1
    assert float(valid_df.iloc[0]["attendance_pct"]) == 88.5


def test_database_url_resolution_and_credential_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify DATABASE_URL PostgreSQL parsing masks credentials and falls back to SQLite when unset."""
    from src.db import resolve_database_config

    monkeypatch.delenv("DATABASE_URL", raising=False)
    local_cfg = resolve_database_config()
    assert local_cfg["backend"] == "sqlite"
    assert local_cfg["is_external"] is False

    monkeypatch.setenv("DATABASE_URL", "postgresql://admin:SuperSecretPwd@db.example.com:5432/edutrack")
    pg_cfg = resolve_database_config()
    assert pg_cfg["backend"] == "postgresql"
    assert pg_cfg["is_external"] is True
    assert "SuperSecretPwd" not in pg_cfg["masked_url"]
    assert "db.example.com:5432/edutrack" in pg_cfg["masked_url"]


def test_cross_platform_configs_and_gitignore() -> None:
    """Verify Capacitor/Tauri starter configs are valid JSON and .gitignore excludes sensitive files."""
    import json

    cap_path = ROOT_DIR / "platforms" / "capacitor" / "capacitor.config.json"
    tauri_path = ROOT_DIR / "platforms" / "tauri" / "tauri.conf.json"
    guide_path = ROOT_DIR / "platforms" / "README.md"

    assert cap_path.exists() and tauri_path.exists() and guide_path.exists()
    cap_data = json.loads(cap_path.read_text(encoding="utf-8"))
    tauri_data = json.loads(tauri_path.read_text(encoding="utf-8"))
    assert cap_data["appId"] == "ai.edutrack.portal"
    assert cap_data["server"]["cleartext"] is False
    assert tauri_data["identifier"] == "ai.edutrack.desktop"

    gitignore = (ROOT_DIR.parent / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", ".streamlit/secrets.toml", ".venv/", "*.db"):
        assert pattern in gitignore
