"""
test_academic_manager.py - Comprehensive Unit & Integration Tests for Edu Track AI.

Tests:
1. Subject registration and curriculum listing
2. Mark entry and boundary validations
3. Attendance recording and percentage calculation
4. Empty-record edge cases (zero division safety)
5. Idempotent academic seeding from CSV
6. Student, class, and semester report generation
"""

import sys
from pathlib import Path
import pytest

# Ensure student-performance-ai package is on sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.db import init_db, add_student, get_connection
from src.academic_manager import (
    add_subject,
    list_subjects,
    record_assessment,
    record_attendance,
    bulk_record_attendance,
    calculate_attendance_summary,
    calculate_marks_summary,
    seed_academic_data_from_csv,
    compute_attendance_percentage,
    compute_score_percentage,
    ValidationError,
    DuplicateSubjectError,
    StudentNotFoundError,
    SubjectNotFoundError
)
from src.reports import (
    generate_student_report,
    generate_class_report,
    generate_semester_report
)


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    """Fixture providing an isolated SQLite database path with seeded base student."""
    db_file = tmp_path / "academic_test.db"
    init_db(db_file)
    add_student(
        student_id="STU1001",
        full_name="Aarav Sharma",
        department="Computer Science",
        semester=3,
        db_path=db_file
    )
    return db_file


def test_add_subject_and_list(temp_db: Path):
    """Test subject registration and listing by department / semester."""
    s1_id = add_subject(
        subject_code="CS301",
        subject_name="Data Structures",
        department="Computer Science",
        semester=3,
        max_marks=100,
        credits=4,
        db_path=temp_db
    )
    assert s1_id > 0

    s2_id = add_subject(
        subject_code="CS302",
        subject_name="Database Systems",
        department="Computer Science",
        semester=3,
        credits=3,
        db_path=temp_db
    )
    assert s2_id > 0

    # Duplicate subject code should raise DuplicateSubjectError
    with pytest.raises(DuplicateSubjectError):
        add_subject(
            subject_code="CS301",
            subject_name="Duplicate Code Test",
            department="Computer Science",
            semester=3,
            db_path=temp_db
        )

    # List subjects
    cs_subjects = list_subjects(department="Computer Science", db_path=temp_db)
    assert len(cs_subjects) == 2
    assert {s["subject_code"] for s in cs_subjects} == {"CS301", "CS302"}

    # Validation errors
    with pytest.raises(ValidationError):
        add_subject("CS999", "Name", "CS", semester=15, db_path=temp_db)


def test_mark_entry_and_boundaries(temp_db: Path):
    """Test mark entry, score boundaries (0 to max_marks), and error handling."""
    add_subject("CS301", "Data Structures", "Computer Science", 3, db_path=temp_db)

    # Valid score
    rec_id = record_assessment(
        student_id="STU1001",
        subject_code="CS301",
        assessment_type="Quiz",
        marks_obtained=85.5,
        max_marks=100.0,
        topic="Binary Trees",
        db_path=temp_db
    )
    assert rec_id > 0

    # Scores exactly at bounds
    assert record_assessment("STU1001", "CS301", "Assignment", 0.0, 100.0, db_path=temp_db) > 0
    assert record_assessment("STU1001", "CS301", "Assignment", 100.0, 100.0, db_path=temp_db) > 0

    # Out of bounds: negative score
    with pytest.raises(ValidationError) as exc:
        record_assessment("STU1001", "CS301", "Quiz", -5.0, 100.0, db_path=temp_db)
    assert "Score out of range" in str(exc.value)

    # Out of bounds: score exceeds max_marks
    with pytest.raises(ValidationError) as exc:
        record_assessment("STU1001", "CS301", "Quiz", 105.0, 100.0, db_path=temp_db)
    assert "Score out of range" in str(exc.value)

    # Unknown student_id
    with pytest.raises(StudentNotFoundError):
        record_assessment("UNKNOWN_STU", "CS301", "Quiz", 50.0, 100.0, db_path=temp_db)

    # Unknown subject_code
    with pytest.raises(SubjectNotFoundError):
        record_assessment("STU1001", "UNKNOWN_CODE", "Quiz", 50.0, 100.0, db_path=temp_db)


def test_attendance_recording_and_percentage_calculation(temp_db: Path):
    """Test recording attendance and calculating attendance percentage with late weighting."""
    # Test helper functions directly
    assert compute_attendance_percentage(present_count=3, late_count=2, total_sessions=5) == 80.0
    assert compute_attendance_percentage(present_count=0, late_count=0, total_sessions=0) == 0.0
    assert compute_score_percentage(total_obtained=85.0, total_max=100.0) == 85.0
    assert compute_score_percentage(total_obtained=0.0, total_max=0.0) == 0.0

    add_subject("CS301", "Data Structures", "Computer Science", 3, db_path=temp_db)

    # Record 4 sessions: 3 Present, 1 Late (effective present = 3 + 0.5 = 3.5; 3.5 / 4 = 87.5%)
    record_attendance("STU1001", "CS301", "Present", session_date="2026-11-01", db_path=temp_db)
    record_attendance("STU1001", "CS301", "Present", session_date="2026-11-02", db_path=temp_db)
    record_attendance("STU1001", "CS301", "Present", session_date="2026-11-03", db_path=temp_db)
    record_attendance("STU1001", "CS301", "Late", session_date="2026-11-04", db_path=temp_db)

    summary = calculate_attendance_summary("STU1001", "CS301", db_path=temp_db)
    assert summary["total_classes"] == 4
    assert summary["attended_count"] == 4
    assert summary["present_count"] == 3
    assert summary["late_count"] == 1
    assert summary["absent_count"] == 0
    assert summary["attendance_percentage"] == 87.5
    assert summary["is_low_attendance"] is False

    # Add 1 Absent (3 Present, 1 Late, 1 Absent: 3.5 / 5 = 70.0% -> triggers low attendance flag)
    record_attendance("STU1001", "CS301", "Absent", session_date="2026-11-05", db_path=temp_db)
    updated_summary = calculate_attendance_summary("STU1001", "CS301", db_path=temp_db)
    assert updated_summary["total_classes"] == 5
    assert updated_summary["attendance_percentage"] == 70.0
    assert updated_summary["is_low_attendance"] is True


def test_empty_record_edge_cases(temp_db: Path):
    """Verify safe division-by-zero handling when zero attendance or mark records exist."""
    add_subject("CS301", "Data Structures", "Computer Science", 3, db_path=temp_db)

    # Empty attendance
    att_empty = calculate_attendance_summary("STU1001", "CS301", db_path=temp_db)
    assert att_empty["total_classes"] == 0
    assert att_empty["attended_count"] == 0
    assert att_empty["attendance_percentage"] == 0.0
    assert att_empty["is_low_attendance"] is False

    # Empty marks
    marks_empty = calculate_marks_summary("STU1001", "CS301", db_path=temp_db)
    assert marks_empty["total_marks_obtained"] == 0.0
    assert marks_empty["total_max_marks"] == 0.0
    assert marks_empty["average_percentage"] == 0.0
    assert marks_empty["assessment_breakdown"] == {}
    assert marks_empty["topic_breakdown"] == {}


def test_idempotent_csv_seeding(temp_db: Path):
    """Verify that seed_academic_data_from_csv operates idempotently without duplicates on re-runs."""
    stats1 = seed_academic_data_from_csv(db_path=temp_db)
    assert stats1["subjects_seeded"] >= 1
    assert stats1["academic_records_seeded"] >= 1
    assert stats1["attendance_records_seeded"] >= 1

    # Second run should insert 0 new records
    stats2 = seed_academic_data_from_csv(db_path=temp_db)
    assert stats2["subjects_seeded"] == 0
    assert stats2["academic_records_seeded"] == 0
    assert stats2["attendance_records_seeded"] == 0


def test_student_report_generation(temp_db: Path):
    """Verify student report generation with strongest/weakest topics."""
    add_subject("CS301", "Data Structures", "Computer Science", 3, db_path=temp_db)
    add_subject("CS302", "Database Systems", "Computer Science", 3, db_path=temp_db)

    record_assessment("STU1001", "CS301", "Quiz", 45.0, 50.0, topic="Binary Trees", db_path=temp_db)
    record_assessment("STU1001", "CS302", "Quiz", 20.0, 50.0, topic="Normalization", db_path=temp_db)
    record_attendance("STU1001", "CS301", "Present", db_path=temp_db)

    rep = generate_student_report("STU1001", db_path=temp_db)
    assert rep["student_id"] == "STU1001"
    assert rep["strongest_subject"]["subject_code"] == "CS301"
    assert rep["weakest_subject"]["subject_code"] == "CS302"
    assert any(t["topic"] == "Normalization" for t in rep["weakest_topics"])


def test_class_report_generation(temp_db: Path):
    """Verify class report generation, class averages, and at-risk student flagging."""
    add_student("STU1002", "Priya Patel", "Computer Science", 3, db_path=temp_db)
    add_subject("CS301", "Data Structures", "Computer Science", 3, db_path=temp_db)

    # STU1001: low marks (40%)
    record_assessment("STU1001", "CS301", "Quiz", 20.0, 50.0, db_path=temp_db)
    record_attendance("STU1001", "CS301", "Present", db_path=temp_db)

    # STU1002: high marks (90%)
    record_assessment("STU1002", "CS301", "Quiz", 45.0, 50.0, db_path=temp_db)
    record_attendance("STU1002", "CS301", "Present", db_path=temp_db)

    class_rep = generate_class_report("Computer Science", 3, db_path=temp_db)
    assert class_rep["total_students"] == 2
    assert class_rep["at_risk_count"] == 1
    assert class_rep["students_needing_attention"][0]["student_id"] == "STU1001"


def test_semester_report_generation(temp_db: Path):
    """Verify semester-level roll-up across departments and subjects."""
    add_student("STU1003", "Rohan Verma", "Data Science", 3, db_path=temp_db)
    add_subject("CS301", "Data Structures", "Computer Science", 3, db_path=temp_db)
    add_subject("DS301", "Machine Learning", "Data Science", 3, db_path=temp_db)

    record_assessment("STU1001", "CS301", "Quiz", 40.0, 50.0, db_path=temp_db)
    record_assessment("STU1003", "DS301", "Quiz", 45.0, 50.0, db_path=temp_db)

    sem_rep = generate_semester_report(3, db_path=temp_db)
    assert sem_rep["semester"] == 3
    assert sem_rep["total_departments"] >= 2
    assert sem_rep["total_enrolled_students"] >= 2


def test_faculty_exam_marks_and_section_attendance(temp_db: Path):
    """Verify Mid-Sem, End-Sem, CCA upsert validation, section attendance, and SQLite retrieval."""
    from src.academic_manager import upsert_faculty_exam_marks, get_faculty_records

    add_subject("CS401", "Data Structures", "CSE", 4, db_path=temp_db)

    # Record attendance with section
    record_attendance("STU1001", "CS401", "Present", session_date="2026-11-20", section="Sec-A", db_path=temp_db)
    record_attendance("STU1001", "CS401", "Absent", session_date="2026-11-21", section="Sec-A", db_path=temp_db)

    # Upsert Mid-Sem, End-Sem, and CCA marks
    upsert_faculty_exam_marks("STU1001", "CS401", "Mid-Sem", 40.0, 50.0, db_path=temp_db)
    upsert_faculty_exam_marks("STU1001", "CS401", "End-Sem", 75.0, 100.0, db_path=temp_db)
    upsert_faculty_exam_marks("STU1001", "CS401", "CCA", 24.0, 25.0, db_path=temp_db)

    # Update Mid-Sem score in place
    upsert_faculty_exam_marks("STU1001", "CS401", "Mid-Sem", 45.0, 50.0, db_path=temp_db)

    # Out-of-range validation
    with pytest.raises(ValidationError):
        upsert_faculty_exam_marks("STU1001", "CS401", "CCA", 30.0, 25.0, db_path=temp_db)

    records = get_faculty_records(section="Sec-A", subject_code="CS401", student_id="STU1001", db_path=temp_db)
    assert len(records["attendance_records"]) == 2
    assert len(records["marks_records"]) == 3
    mid_sem = [m for m in records["marks_records"] if m["assessment_type"] == "Mid-Sem"][0]
    assert mid_sem["marks_obtained"] == 45.0
    assert mid_sem["percentage"] == 90.0
