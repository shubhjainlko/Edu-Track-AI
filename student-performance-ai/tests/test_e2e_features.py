"""End-to-end feature and regression tests for Edu Track AI."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.generate_cluster_cohort import seed_cluster_cohort_and_users, seed_risk_test_students
from src.academic_manager import (
    ValidationError,
    calculate_attendance_summary,
    calculate_marks_summary,
    get_faculty_records,
    record_attendance,
    upsert_faculty_exam_marks,
)
from src.auth import create_user, delete_user, list_users
from src.db import list_audit_logs, log_audit_event
from src.integrations.gemini_client import generate_assistant_reply
from src.integrations.youtube_client import search_youtube_lessons
from src.recommendations import build_recommendation_plan
from src.security.rbac import (
    PERM_SYSTEM_ADMIN,
    PermissionDeniedError,
    require_permission,
    require_student_access,
)
from src.security.sanitization import sanitize_csv_cell, validate_uploaded_csv


def test_e2e_landing_page_and_auth_flows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify landing page st.stop() gate, 3 login tabs, argon2id logins (Admin/Teacher/STU201/STU216), and invalid login rejection."""
    import py_compile

    app_path = ROOT_DIR / "app.py"
    py_compile.compile(str(app_path), doraise=True)
    app_src = app_path.read_text(encoding="utf-8")
    tree = ast.parse(app_src)
    assert any(isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "stop" for n in ast.walk(tree))
    for label in ("🛡️ Admin", "👨‍🏫 Staff / Faculty", "🎓 Student"):
        assert label in app_src
    assert "login_lockout_until" in app_src

    db_file = tmp_path / "e2e_auth.db"
    monkeypatch.setenv("EDUTRACK_DB_PATH", str(db_file))
    seed_cluster_cohort_and_users(db_path=db_file, include_demo_users=True)
    seed_risk_test_students(db_path=db_file)

    # Verify Argon2id verification against seeded test accounts and wrong-password rejection
    from argon2 import PasswordHasher, Type
    from argon2.exceptions import VerifyMismatchError
    from src.db import get_connection
    ph = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4, type=Type.ID)
    with get_connection(db_file) as conn:
        for email, pwd, expected_role, expected_sid in [
            ("admin_local", "Admin@EduTrack2026", "Admin", None),
            ("teacher_local", "Teacher@EduTrack2026", "Teacher", None),
            ("student_stu201", "Student@EduTrack2026", "Student", "STU201"),
            ("ishaan.verma@edutrack.local", "StudentPass@123", "Student", "STU216"),
        ]:
            row = conn.execute(
                "SELECT username, password_hash, role, student_id FROM users WHERE username = ?",
                (email,),
            ).fetchone()
            assert row is not None
            assert row["role"] == expected_role
            assert row["student_id"] == expected_sid
            assert ph.verify(row["password_hash"], pwd) is True
            with pytest.raises(VerifyMismatchError):
                ph.verify(row["password_hash"], "WrongPass!")


def test_e2e_faculty_attendance_and_exam_marks_persistence(tmp_path: Path) -> None:
    """Verify Faculty attendance & Mid-Sem/End-Sem/CCA marks across Sec-A/B/C, bounds validation, and SQLite persistence."""
    db_file = tmp_path / "e2e_faculty.db"
    seed_cluster_cohort_and_users(db_path=db_file, include_demo_users=False)
    seed_risk_test_students(db_path=db_file)

    # Out-of-range marks must raise ValidationError
    with pytest.raises(ValidationError):
        upsert_faculty_exam_marks("STU216", "CS401", "Mid-Sem", 120.0, 100.0, db_path=db_file)
    with pytest.raises(ValidationError):
        upsert_faculty_exam_marks("STU216", "CS401", "CCA", -5.0, 100.0, db_path=db_file)

    # Valid updates across Sec-A, Sec-B, Sec-C
    upsert_faculty_exam_marks("STU216", "CS401", "Mid-Sem", 55.0, 100.0, recorded_date="2026-11-28", db_path=db_file)
    upsert_faculty_exam_marks("STU218", "CS403", "End-Sem", 61.0, 100.0, recorded_date="2026-11-28", db_path=db_file)
    upsert_faculty_exam_marks("STU220", "MATH401", "CCA", 63.0, 100.0, recorded_date="2026-11-28", db_path=db_file)
    record_attendance("STU219", "CS404", status="Present", session_date="2026-11-28", section="Sec-B", db_path=db_file)

    rec_a = get_faculty_records(section="Sec-A", subject_code="CS401", db_path=db_file)
    assert any(m["student_id"] == "STU216" and m["assessment_type"] == "Mid-Sem" and m["marks_obtained"] == 55.0 for m in rec_a["marks_records"])

    att_sum = calculate_attendance_summary("STU219", db_path=db_file)
    marks_sum = calculate_marks_summary("STU216", db_path=db_file)
    assert att_sum["total_classes"] >= 1
    assert {"Mid-Sem", "End-Sem", "CCA"}.issubset(marks_sum["assessment_breakdown"].keys())
    assert marks_sum["average_percentage"] > 0.0


def test_e2e_student_isolation_study_plan_and_admin_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Student self-only isolation, study plan, API fallbacks, and Admin user CRUD + audit logs."""
    db_file = tmp_path / "e2e_roles.db"
    seed_cluster_cohort_and_users(db_path=db_file, include_demo_users=True)
    seed_risk_test_students(db_path=db_file)

    stu_user = {"username": "ishaan.verma@edutrack.local", "role": "Student", "student_id": "STU216"}
    require_student_access(stu_user, "STU216")
    with pytest.raises(PermissionDeniedError):
        require_student_access(stu_user, "STU201")
    with pytest.raises(PermissionDeniedError):
        require_permission(stu_user, PERM_SYSTEM_ADMIN)

    # Study plan for high-risk STU216
    plan = build_recommendation_plan(
        {
            "student_id": "STU216",
            "full_name": "Ishaan Verma",
            "subject": "Data Structures",
            "weak_topic": "Dynamic Programming",
            "attendance_pct": 62.0,
            "assignment_avg": 48.0,
            "quiz_avg": 46.0,
            "historical_score": 47.0,
            "final_exam_score": 48.0,
        },
        target_horizon_weeks=2,
    )
    assert plan["priority_level"] in ("High", "Medium", "Low")
    assert len(plan["learning_resources"]) >= 1

    # Missing API keys -> safe fallback without crash
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    monkeypatch.setattr("src.integrations.gemini_client._load_dotenv_if_available", lambda: None)
    monkeypatch.setattr("src.integrations.youtube_client._load_dotenv_if_available", lambda: None)
    g_res = generate_assistant_reply("Help me study", "Be concise")
    y_res = search_youtube_lessons("Dynamic Programming", subject="Data Structures")
    assert g_res["source"] == "fallback" and g_res["text"]
    assert y_res["source"] == "fallback" and len(y_res["items"]) == 1

    # Admin user CRUD + audit log
    created = create_user("e2e_faculty", "FacultyPass@123", "Teacher", "Dr. E2E", db_path=db_file)
    log_audit_event("admin@edutrack.local", "Admin", "Create User", target=created["username"], db_path=db_file)
    assert any(u["username"] == "e2e_faculty" for u in list_users(db_path=db_file))
    assert delete_user("e2e_faculty", db_path=db_file) is True
    assert any(a["action"] == "Create User" and a["target"] == "e2e_faculty" for a in list_audit_logs(db_path=db_file))

    # Security checks
    assert sanitize_csv_cell("=1+1") == "'=1+1"
    with pytest.raises(ValueError):
        validate_uploaded_csv("bad.txt", b"a,b\n1,2\n")


def test_design_system_shell_and_capabilities_grid() -> None:
    """Verify design tokens, chamfered utility class, left rail/header shell, and 3x2 capabilities grid."""
    styles_src = (ROOT_DIR / "ui" / "styles.py").read_text(encoding="utf-8")
    for token in (
        "#6366F1",
        "#0B3B60",
        "#374151",
        "Plus Jakarta Sans",
        "Inter",
        "chamfer-br",
        "polygon(0 0, 100% 0, 100% calc(100% - 14px), calc(100% - 14px) 100%, 0 100%)",
        "64px",
        "Launch Dashboard",
    ):
        assert token in styles_src

    for cap in (
        "AI Predictive Grading",
        "Automated Attendance Sync",
        "Curriculum & Outcome Mapping",
        "Real-Time Risk Alerts",
        "Accreditation & NAAC/NBA Analytics",
        "Smart Exam Scheduling",
    ):
        assert cap in styles_src

    for sec_token in (
        "PLATFORM MODULES",
        "Academic Tracking",
        "AI Performance Insights",
        "Examination &amp; Results" if False else "Examination & Results",
        "READ MORE ↗",
        "ABOUT EDU TRACK AI",
        "EXPLORE PLATFORM ↗",
        "OUTCOME OVERVIEW",
        "REAL-TIME INSTITUTIONAL IMPACT",
        "98.4%",
        "42%",
        "150+",
        "SUPPORTED ECOSYSTEMS",
        "Google Classroom",
        "Moodle",
        "Canvas",
        "SAP",
        "AI TRACKING MODULES",
        "#0D9488",
    ):
        assert sec_token in styles_src

    assert (ROOT_DIR / "ui" / "assets" / "collaboration_dashboard.png").exists()
    assert (ROOT_DIR / "ui" / "assets" / "campus_preview.png").exists()
    assert (ROOT_DIR / "static" / "logo.png").exists()
    assert (ROOT_DIR / "static" / "favicon.ico").exists()
