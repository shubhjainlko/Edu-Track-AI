"""Phase 2 (PDF Report Cards, Multi-Term/Cohort Trends & Student Goals) pytest suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.db import init_db
from src.eda import compute_semester_and_cohort_trends
from src.goals import list_student_goals, set_student_goal, update_goal_progress
from src.pdf_reports import generate_class_summary_pdf, generate_student_report_pdf


def test_pdf_report_card_and_class_summary_generation() -> None:
    """Verify student and class PDF generation produce valid %PDF- bytes and enforce RBAC."""
    stu_profile = {
        "student_id": "STU601",
        "full_name": "Kavya Menon",
        "department": "CSE",
        "semester": 4,
        "section": "Sec-A",
        "attendance_pct": 86.5,
        "predicted_marks": 82.0,
        "risk_tier": "Low Risk",
    }
    pdf_bytes = generate_student_report_pdf(
        stu_profile,
        academic_records=[{"subject_code": "CS401", "assessment_type": "Mid-Sem", "marks_obtained": 84, "max_marks": 100}],
        actor={"role": "Student", "student_id": "STU601"},
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500

    # Cross-student PDF export must be denied
    with pytest.raises(PermissionError):
        generate_student_report_pdf(stu_profile, actor={"role": "Student", "student_id": "STU999"})

    # Linked Parent can export own child's PDF, but not class summary PDF
    parent_pdf = generate_student_report_pdf(stu_profile, actor={"role": "Parent", "student_id": "STU601"})
    assert parent_pdf.startswith(b"%PDF-")

    df_cohort = pd.DataFrame([stu_profile])
    with pytest.raises(PermissionError):
        generate_class_summary_pdf(df_cohort, actor={"role": "Parent", "student_id": "STU601"})

    cls_pdf = generate_class_summary_pdf(df_cohort, section_label="Sec-A", actor={"role": "Teacher"})
    assert cls_pdf.startswith(b"%PDF-")


def test_multi_term_and_cohort_trends() -> None:
    """Verify semester-over-semester delta and single-term/empty fallbacks."""
    df_multi = pd.DataFrame(
        [
            {"student_id": "S1", "semester": 3, "section": "Sec-A", "attendance_pct": 80.0, "final_exam_score": 70.0, "risk_tier": "Medium Risk"},
            {"student_id": "S2", "semester": 3, "section": "Sec-B", "attendance_pct": 76.0, "final_exam_score": 66.0, "risk_tier": "High Risk"},
            {"student_id": "S1", "semester": 4, "section": "Sec-A", "attendance_pct": 88.0, "final_exam_score": 82.0, "risk_tier": "Low Risk"},
            {"student_id": "S2", "semester": 4, "section": "Sec-B", "attendance_pct": 82.0, "final_exam_score": 74.0, "risk_tier": "Low Risk"},
        ]
    )
    res = compute_semester_and_cohort_trends(df_multi)
    assert res["is_single_term"] is False
    assert res["semester_over_semester_delta"] == 10.0
    assert len(res["semester_trends"]) == 2
    assert not res["cohort_comparison"].empty

    single = compute_semester_and_cohort_trends(df_multi[df_multi["semester"] == 4])
    assert single["is_single_term"] is True
    assert single["semester_over_semester_delta"] is None

    empty = compute_semester_and_cohort_trends(pd.DataFrame())
    assert empty["semester_trends"].empty


def test_student_goals_tracking_and_isolation(tmp_path: Path) -> None:
    """Verify student goal creation, progress updates, Achieved status, and RBAC isolation."""
    db_file = tmp_path / "goals.db"
    init_db(db_file)

    stu_actor = {"role": "Student", "student_id": "STU701"}
    parent_actor = {"role": "Parent", "student_id": "STU701"}
    other_stu = {"role": "Student", "student_id": "STU999"}

    goal = set_student_goal(
        "STU701",
        "marks",
        target_value=85.0,
        subject_code="CS401",
        current_value=70.0,
        milestone_note="Solve 10 DP problems weekly",
        actor=stu_actor,
        db_path=db_file,
    )
    assert goal["status"] == "Active"
    assert goal["progress_pct"] == pytest.approx(82.4, abs=0.2)

    updated = update_goal_progress(goal["id"], 88.0, actor=stu_actor, db_path=db_file)
    assert updated["status"] == "Achieved"
    assert updated["progress_pct"] == 100.0

    # Parent can read linked student's goals, cannot modify
    assert len(list_student_goals("STU701", actor=parent_actor, db_path=db_file)) == 1
    with pytest.raises(PermissionError):
        set_student_goal("STU701", "attendance", 90.0, actor=parent_actor, db_path=db_file)

    # Other student cannot read or modify STU701's goals
    with pytest.raises(PermissionError):
        list_student_goals("STU701", actor=other_stu, db_path=db_file)
    with pytest.raises(PermissionError):
        update_goal_progress(goal["id"], 50.0, actor=other_stu, db_path=db_file)
