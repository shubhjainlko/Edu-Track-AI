"""
tests/test_university_and_study_upgrades.py - Tests for CSV import preview,
sanitized exports, intervention audit logging, What-If bounds, and spaced repetition.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_csv_marks_validation_preview_sanitization_and_commit(tmp_path: Path) -> None:
    from src.academic_manager import add_subject, calculate_marks_summary
    from src.csv_importer import commit_validated_marks_rows, parse_and_validate_marks_csv
    from src.db import init_db, list_audit_logs, upsert_student

    db_file = tmp_path / "csv_import.db"
    init_db(db_file)
    upsert_student(
        {"student_id": "STU201", "full_name": "Aarav Sharma", "department": "CSE", "semester": 4},
        db_path=db_file,
    )
    add_subject("CS401", "Data Structures", "CSE", 4, db_path=db_file)

    csv_text = (
        "student_id,subject_code,assessment_type,marks_obtained,max_marks,topic,recorded_date\n"
        "STU201,CS401,Mid-Sem,82,100,Trees,2026-11-10\n"
        "=CMD,CS401,Mid-Sem,120,100,Trees,2026-11-10\n"
        "STU201,UNKNOWN,Quiz,10,100,Trees,bad-date\n"
    )
    parsed = parse_and_validate_marks_csv(csv_text, db_path=db_file)
    assert parsed["ok"] is True
    assert parsed["total_rows"] == 3
    assert len(parsed["valid_rows"]) == 1
    assert len(parsed["invalid_rows"]) == 2
    assert parsed["invalid_rows"][0]["student_id"].startswith("'=CMD")

    saved = commit_validated_marks_rows(parsed["valid_rows"], actor_username="faculty_1", db_path=db_file)
    assert saved == 1
    summary = calculate_marks_summary("STU201", subject_code="CS401", db_path=db_file)
    assert summary["average_percentage"] == 82.0

    logs = list_audit_logs(limit=5, db_path=db_file)
    assert any(entry["action"] == "Batch CSV Marks Import" for entry in logs)


def test_intervention_completed_status_and_audit_logging(tmp_path: Path) -> None:
    from src.db import list_audit_logs
    from src.interventions import get_intervention, log_intervention, update_intervention

    db_file = tmp_path / "interventions_audit.db"
    iid = log_intervention(
        student_id="STU216",
        action_taken="Scheduled DSA remedial mentoring",
        subject_code="CS401",
        status="Open",
        actor_username="teacher.sec",
        actor_role="Teacher",
        db_path=db_file,
    )
    assert iid > 0
    assert update_intervention(
        iid,
        db_path=db_file,
        actor_username="teacher.sec",
        actor_role="Teacher",
        status="Completed",
    ) is True
    assert get_intervention(iid, db_path=db_file)["status"] == "Completed"

    logs = list_audit_logs(limit=10, db_path=db_file)
    actions = [entry["action"] for entry in logs]
    assert "Log Intervention" in actions
    assert "Update Intervention" in actions


def test_what_if_simulator_and_spaced_repetition_student_isolation(tmp_path: Path) -> None:
    from src.recommendations import simulate_student_what_if
    from src.security.rbac import ROLE_STUDENT, PermissionDeniedError, require_student_access
    from src.study_habits import get_spaced_repetition_schedule, log_study_checkin

    # What-If simulator bounds & isolation
    actor = {"username": "aarav.sharma@edutrack.local", "role": ROLE_STUDENT, "student_id": "STU201"}
    require_student_access(actor, "STU201")
    res = simulate_student_what_if(
        {"student_id": "STU201", "attendance_pct": 70.0, "assignment_avg": 65.0, "quiz_avg": 62.0, "final_exam_score": 66.0},
        target_attendance_pct=90.0,
        target_assessment_pct=85.0,
    )
    assert 0.0 <= res["estimated_score_pct"] <= 100.0
    assert res["estimated_score_pct"] > 66.0

    with pytest.raises(PermissionDeniedError):
        require_student_access(actor, "STU216")

    # Spaced-repetition (+1, +3, +7 day) checklist & student isolation
    db_file = tmp_path / "sr_habits.db"
    day0 = date(2026, 11, 1)
    log_study_checkin("STU201", "Dynamic Programming", 45, True, checkin_date=day0, notes="Base DP patterns", db_path=db_file)
    log_study_checkin("STU201", "Dynamic Programming", 20, True, checkin_date=day0 + timedelta(days=1), db_path=db_file)
    log_study_checkin("STU202", "Graph Theory", 30, True, checkin_date=day0, notes="Private note", db_path=db_file)

    sr_201 = get_spaced_repetition_schedule("STU201", as_of_date=day0 + timedelta(days=3), db_path=db_file)
    assert len(sr_201) == 1
    assert sr_201[0]["topic"] == "Dynamic Programming"
    assert sr_201[0]["+1d"].startswith("Reviewed")
    assert sr_201[0]["+3d"].startswith("Due Today")
    assert sr_201[0]["+7d"].startswith("Upcoming")
