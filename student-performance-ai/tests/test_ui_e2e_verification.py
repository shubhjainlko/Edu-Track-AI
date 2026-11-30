"""E2E UI verification for landing page, 3 role logins, attendance/exam marks, and zero secret leaks."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.generate_cluster_cohort import seed_cluster_cohort_and_users, seed_risk_test_students
from src.academic_manager import ValidationError, get_faculty_records, record_attendance, upsert_faculty_exam_marks
from src.auth import authenticate_user
from src.db import get_connection, init_db
from src.prediction import predict_student_profile
from src.recommendations import build_recommendation_plan
from ui.components.primitives import format_user_error

_FORBIDDEN_LEAKS = ("Traceback (most recent call last)", "postgresql://", "postgres://", "AIza", "sk-", "npg_")


class _DummyCtx:
    def __enter__(self) -> "_DummyCtx":
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False

    def __getattr__(self, _name: str) -> Any:
        return lambda *a, **kw: None


def _patch_streamlit_ui(monkeypatch: pytest.MonkeyPatch, target_mod: Any, captured: List[str], session_state: dict) -> None:
    st_obj = target_mod.st
    monkeypatch.setattr(st_obj, "session_state", session_state)
    monkeypatch.setattr(st_obj, "markdown", lambda val, **kw: captured.append(str(val)))
    monkeypatch.setattr(st_obj, "caption", lambda val, **kw: captured.append(str(val)))
    monkeypatch.setattr(st_obj, "subheader", lambda val, **kw: captured.append(str(val)))
    monkeypatch.setattr(st_obj, "write", lambda *args, **kw: captured.extend(str(a) for a in args))
    monkeypatch.setattr(st_obj, "error", lambda val, **kw: captured.append(f"ERROR:{val}"))
    monkeypatch.setattr(st_obj, "warning", lambda val, **kw: captured.append(f"WARN:{val}"))
    monkeypatch.setattr(st_obj, "success", lambda val, **kw: captured.append(f"OK:{val}"))
    monkeypatch.setattr(st_obj, "info", lambda val, **kw: captured.append(f"INFO:{val}"))
    monkeypatch.setattr(st_obj, "columns", lambda spec, **kw: [_DummyCtx() for _ in (range(spec) if isinstance(spec, int) else spec)])
    monkeypatch.setattr(st_obj, "tabs", lambda labels: [_DummyCtx() for _ in labels])
    monkeypatch.setattr(st_obj, "container", lambda **kw: _DummyCtx())
    monkeypatch.setattr(st_obj, "expander", lambda *a, **kw: _DummyCtx())
    monkeypatch.setattr(st_obj, "form", lambda *a, **kw: _DummyCtx())
    monkeypatch.setattr(st_obj, "button", lambda *a, **kw: False)
    monkeypatch.setattr(st_obj, "form_submit_button", lambda *a, **kw: False)
    monkeypatch.setattr(st_obj, "download_button", lambda *a, **kw: False)
    monkeypatch.setattr(st_obj, "text_input", lambda *a, **kw: "")
    monkeypatch.setattr(st_obj, "selectbox", lambda label, opts, **kw: (opts[0] if opts else ""))
    monkeypatch.setattr(st_obj, "number_input", lambda *a, **kw: kw.get("value", 0.0))
    monkeypatch.setattr(st_obj, "slider", lambda *a, **kw: kw.get("value", 75.0))
    monkeypatch.setattr(st_obj, "dataframe", lambda *a, **kw: None)
    monkeypatch.setattr(st_obj, "plotly_chart", lambda *a, **kw: None)
    monkeypatch.setattr(st_obj, "data_editor", lambda df, **kw: df)


def _assert_no_leaks(rendered: List[str]) -> None:
    joined = "\n".join(rendered)
    for token in _FORBIDDEN_LEAKS:
        assert token not in joined, f"Secret/traceback leak detected: {token}"


def test_landing_page_and_three_role_toggles_render_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify landing page sections and Admin/Staff-Faculty/Student role toggles render cleanly."""
    import ui.pages.login as login_mod

    db_file = tmp_path / "landing_ui.db"
    init_db(db_file)
    captured: List[str] = []
    sess: dict = {"theme_mode": "light"}
    _patch_streamlit_ui(monkeypatch, login_mod, captured, sess)
    monkeypatch.setattr(login_mod, "render_role_chatbot", lambda **kw: captured.append(kw.get("title", "")))
    monkeypatch.setattr(login_mod, "render_privacy_policy_view", lambda **kw: captured.append("Privacy Policy"), raising=False)

    for role_toggle, expected_heading in (
        ("Admin", "Administrator Portal"),
        ("Staff / Faculty", "Faculty & Advisor Portal"),
        ("Student", "Student & Guardian Portal"),
    ):
        captured.clear()
        sess["login_role_toggle"] = role_toggle
        login_mod.render_split_login_page(
            verify_credentials_fn=lambda _u, _p, _d: None,
            complete_login_fn=lambda _u: None,
            db_path=db_file,
        )
        _assert_no_leaks(captured)
        joined = "\n".join(captured)
        assert "Edu Track AI" in joined
        assert expected_heading in joined
        assert "Sign in to your portal" in joined


def test_three_role_logins_and_portals_render_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Argon2id logins and portal rendering for Admin, Teacher, and Student."""
    import ui.pages.admin_portal as adm_mod
    import ui.pages.student_portal as stu_mod
    import ui.pages.teacher_portal as tea_mod

    db_file = tmp_path / "roles_ui.db"
    seed_cluster_cohort_and_users(db_path=db_file, include_demo_users=True)
    seed_risk_test_students(db_path=db_file)

    for uname, pwd, expected_role in (
        ("admin_local", "Admin@EduTrack2026", "Admin"),
        ("teacher_local", "Teacher@EduTrack2026", "Teacher"),
        ("student_stu201", "Student@EduTrack2026", "Student"),
    ):
        user = authenticate_user(uname, pwd, db_path=db_file)
        assert user is not None and user["role"] == expected_role

    df_cohort = pd.DataFrame(
        [
            {
                "student_id": "STU201",
                "full_name": "Aarav Sharma",
                "department": "CSE",
                "semester": 4,
                "section": "Sec-A",
                "attendance_pct": 85.0,
                "study_hours_per_week": 12.0,
                "assignment_avg": 82.0,
                "quiz_avg": 80.0,
                "historical_score": 79.0,
                "predicted_marks": 83.0,
                "risk_tier": "Low Risk",
                "cluster_id": 0,
            }
        ]
    )
    stu_dict = df_cohort.iloc[0].to_dict()
    plan = build_recommendation_plan(stu_dict, predict_student_profile(stu_dict))

    captured: List[str] = []
    sess: dict = {"theme_mode": "light"}
    for mod in (adm_mod, tea_mod, stu_mod):
        _patch_streamlit_ui(monkeypatch, mod, captured, sess)

    adm_mod.render_admin_institutional_overview(
        df_cohort,
        [{"username": "admin_local", "role": "Admin", "full_name": "Admin", "is_active": True}],
        lambda df: df,
    )
    tea_mod.render_teacher_cohort_overview_page(
        df_cohort,
        lambda df: df,
        {"username": "teacher_local", "role": "Teacher"},
        db_file,
    )
    stu_mod.render_student_dashboard_page(stu_dict, plan, "STU201", db_path=db_file)
    _assert_no_leaks(captured)


def test_attendance_and_mid_end_cca_entries_no_leaks(tmp_path: Path) -> None:
    """Verify attendance and Mid-Sem/End-Sem/CCA entries persist and errors never leak secrets."""
    db_file = tmp_path / "entries_ui.db"
    init_db(db_file)
    with get_connection(db_file) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO subjects (subject_code, subject_name, department, semester) VALUES ('CS401', 'Algorithms', 'CSE', 4)"
        )
        conn.execute(
            "INSERT OR IGNORE INTO students (student_id, full_name, department, semester, section) VALUES ('STU216', 'Ishaan Verma', 'CSE', 4, 'Sec-A')"
        )

    record_attendance(
        "STU216",
        "CS401",
        status="Present",
        session_date="2026-11-30",
        section="Sec-A",
        db_path=db_file,
        actor_username="teacher_local",
        actor_role="Teacher",
    )
    for atype, score in (("Mid-Sem", 78.0), ("End-Sem", 82.0), ("CCA", 91.0)):
        upsert_faculty_exam_marks(
            "STU216",
            "CS401",
            atype,
            score,
            100.0,
            recorded_date="2026-11-30",
            db_path=db_file,
            actor_username="teacher_local",
            actor_role="Teacher",
        )

    fac_rec = get_faculty_records(student_id="STU216", subject_code="CS401", db_path=db_file)
    types_saved = {m["assessment_type"] for m in fac_rec["marks_records"]}
    assert {"Mid-Sem", "End-Sem", "CCA"}.issubset(types_saved)
    assert any(a["status"] == "Present" for a in fac_rec["attendance_records"])

    with pytest.raises(ValidationError) as exc_info:
        upsert_faculty_exam_marks("STU216", "CS401", "Mid-Sem", 150.0, 100.0, db_path=db_file)
    safe_msg = format_user_error(exc_info.value)
    _assert_no_leaks([safe_msg])
