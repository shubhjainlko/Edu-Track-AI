"""
test_reports.py - Unit & Integration Tests for Edu Track AI Reporting Engine.

Tests student diagnostic reports (topics, strengths/weaknesses),
class cohort reports (at-risk identification), semester roll-ups, and CSV export.
"""

import sys
from pathlib import Path
import pytest

# Ensure student-performance-ai package is on sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.db import init_db, add_student
from src.academic_manager import add_subject, record_assessment, record_attendance
from src.reports import (
    generate_student_report,
    generate_class_report,
    generate_semester_report,
    export_report_to_csv,
    render_student_summary_html,
    ValidationError,
)


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    """Fixture providing initialized SQLite database with sample students and subjects."""
    db_file = tmp_path / "test_reports.db"
    init_db(db_file)

    # Add students
    add_student("STU1001", "Aarav Sharma", "Computer Science", 3, db_path=db_file)
    add_student("STU1002", "Priya Patel", "Computer Science", 3, db_path=db_file)
    add_student("STU1003", "Rohan Verma", "Data Science", 3, db_path=db_file)

    # Add subjects
    add_subject("CS301", "Data Structures", "Computer Science", 3, db_path=db_file)
    add_subject("CS302", "Database Systems", "Computer Science", 3, db_path=db_file)
    add_subject("DS301", "Machine Learning Basics", "Data Science", 3, db_path=db_file)

    return db_file


def test_generate_student_report(temp_db: Path):
    """Test generating a comprehensive 360 student report with topic diagnostics."""
    # STU1001 records: Strong in CS301 (Recursion: 90%), Weaker in CS302 (Normalization: 45%)
    record_assessment("STU1001", "CS301", "Quiz", 45.0, 50.0, topic="Recursion", db_path=temp_db)
    record_assessment("STU1001", "CS302", "Quiz", 22.5, 50.0, topic="Normalization", db_path=temp_db)

    # Attendance: 3 sessions (2 Present, 1 Absent = 66.7% -> triggers low attendance flag)
    record_attendance("STU1001", "CS301", "Present", session_date="2026-11-01", db_path=temp_db)
    record_attendance("STU1001", "CS301", "Present", session_date="2026-11-02", db_path=temp_db)
    record_attendance("STU1001", "CS301", "Absent", session_date="2026-11-03", db_path=temp_db)

    rep = generate_student_report("STU1001", db_path=temp_db)

    assert rep["student_id"] == "STU1001"
    assert rep["full_name"] == "Aarav Sharma"
    assert rep["overall_attendance_pct"] == 66.7
    assert rep["is_low_attendance"] is True
    assert rep["needs_attention"] is True
    assert any("Low Attendance" in r for r in rep["attention_reasons"])

    # Marks diagnostics
    # Total marks: 45 + 22.5 = 67.5 out of 100 = 67.5%
    assert rep["overall_marks_pct"] == 67.5
    assert rep["strongest_subject"]["subject_code"] == "CS301"
    assert rep["weakest_subject"]["subject_code"] == "CS302"

    # Topics diagnostics
    topics_weak = [t["topic"] for t in rep["weakest_topics"]]
    topics_strong = [t["topic"] for t in rep["strongest_topics"]]
    assert "Normalization" in topics_weak
    assert "Recursion" in topics_strong


def test_generate_class_report(temp_db: Path):
    """Test class cohort analytics and identification of students needing attention."""
    # STU1001: Low attendance (50%)
    record_attendance("STU1001", "CS301", "Present", session_date="2026-11-01", db_path=temp_db)
    record_attendance("STU1001", "CS301", "Absent", session_date="2026-11-02", db_path=temp_db)
    record_assessment("STU1001", "CS301", "Quiz", 40.0, 50.0, db_path=temp_db)

    # STU1002: High attendance (100%), High marks (90%)
    record_attendance("STU1002", "CS301", "Present", session_date="2026-11-01", db_path=temp_db)
    record_attendance("STU1002", "CS301", "Present", session_date="2026-11-02", db_path=temp_db)
    record_assessment("STU1002", "CS301", "Quiz", 45.0, 50.0, db_path=temp_db)

    class_rep = generate_class_report("Computer Science", 3, db_path=temp_db)

    assert class_rep["department"] == "Computer Science"
    assert class_rep["semester"] == 3
    assert class_rep["total_students"] == 2
    assert class_rep["at_risk_count"] == 1

    at_risk_sids = [s["student_id"] for s in class_rep["students_needing_attention"]]
    assert at_risk_sids == ["STU1001"]
    assert len(class_rep["student_roster"]) == 2


def test_generate_semester_report(temp_db: Path):
    """Test institution-wide semester roll-up across multiple departments."""
    record_assessment("STU1001", "CS301", "Quiz", 35.0, 50.0, db_path=temp_db)
    record_assessment("STU1003", "DS301", "Quiz", 45.0, 50.0, db_path=temp_db)

    sem_rep = generate_semester_report(3, db_path=temp_db)

    assert sem_rep["semester"] == 3
    assert sem_rep["total_departments"] == 2
    assert sem_rep["total_enrolled_students"] == 3
    dept_names = [d["department"] for d in sem_rep["departments_summary"]]
    assert "Computer Science" in dept_names
    assert "Data Science" in dept_names


def test_export_report_to_csv(temp_db: Path, tmp_path: Path):
    """Test exporting report data cleanly to CSV."""
    class_rep = generate_class_report("Computer Science", 3, db_path=temp_db)
    output_file = tmp_path / "reports_export" / "class_report.csv"

    exported_path = export_report_to_csv(class_rep["student_roster"], output_file)
    assert Path(exported_path).is_file()

    # Read back to verify contents
    with open(exported_path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "student_id" in content
    assert "full_name" in content
    assert "STU1001" in content


def test_render_student_summary_html_escaping_and_sections(temp_db: Path):
    """Verify HTML escaping of XSS payloads and clean rendering with optional sections."""
    add_student(
        "STU_XSS",
        '<script>alert("xss")</script>',
        'CS & "Engineering"',
        3,
        email='xss@example.com" onclick="alert(1)',
        db_path=temp_db,
    )
    record_assessment(
        "STU_XSS",
        "CS301",
        "Quiz",
        30.0,
        50.0,
        topic='<img src=x onerror=alert(1)>',
        db_path=temp_db,
    )
    rep = generate_student_report("STU_XSS", db_path=temp_db)

    pred_summary = {
        "predicted_marks": 62.5,
        "risk_tier": "Medium Risk",
        "archetype_name": "Balanced <Learner>",
    }
    rec_plan = {
        "executive_summary": "Focus on <b>core concepts</b>.",
        "weak_topics": [
            {"subject": "CS301", "topic": "<script>bad()</script>", "priority": "High", "reason": "Score < 60%"}
        ],
        "weekly_targets": [
            {"week_label": "Week 1", "goal": "Practice 10 problems", "target_score_pct": 70.0}
        ],
    }

    html_out = render_student_summary_html(rep, prediction_summary=pred_summary, recommendation_plan=rec_plan)

    assert html_out.startswith("<!DOCTYPE html>")
    assert "<script>" not in html_out
    assert "<img src=x" not in html_out
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_out
    assert "&lt;img src=x onerror=alert(1)&gt;" in html_out
    assert "Medium Risk" in html_out
    assert "62.5%" in html_out
    assert "Week 1" in html_out
    assert "@media print" in html_out


def test_render_student_summary_html_minimal_and_invalid(temp_db: Path):
    """Verify minimal student report without optional args and ValidationError on empty input."""
    rep = generate_student_report("STU1001", db_path=temp_db)
    html_out = render_student_summary_html(rep)
    assert "Aarav Sharma" in html_out
    assert "AI Diagnostic Forecast" not in html_out

    with pytest.raises(ValidationError):
        render_student_summary_html({})
