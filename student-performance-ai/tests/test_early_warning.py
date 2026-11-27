"""
test_early_warning.py - Unit and Integration Tests for Early Warning Radar Engine.
"""

import sys
from pathlib import Path
import pytest
import sqlite3
import tempfile

# Ensure student-performance-ai package is on sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.db import init_db
from src.student_manager import add_student
from src.academic_manager import add_subject, record_assessment, record_attendance
from src.early_warning import detect_early_warnings, scan_cohort_early_warnings


@pytest.fixture
def temp_db(tmp_path: Path):
    """Fixture providing an isolated initialized SQLite database."""
    db_file = tmp_path / "test_early_warning.db"
    init_db(db_file)
    return str(db_file)


def test_detect_early_warnings_empty_records(temp_db):
    """Verify clean response when student has zero recorded assessments and attendance."""
    add_student("STU9901", "Alex Smith", "Computer Science", 3, db_path=temp_db)
    result = detect_early_warnings("STU9901", db_path=temp_db)

    assert result["student_id"] == "STU9901"
    assert result["student_name"] == "Alex Smith"
    assert result["has_warnings"] is False
    assert result["warning_count"] == 0
    assert result["warning_level"] == "Green"
    assert "assistive" in result["decision_support_note"].lower()


def test_detect_early_warnings_score_drop(temp_db):
    """Verify flagging when recent assessment scores drop by >12% vs earlier baseline."""
    add_student("STU9902", "Bella Brown", "Computer Science", 3, db_path=temp_db)
    add_subject("CS101", "Programming", "Computer Science", 3, db_path=temp_db)

    # 4 Baseline assessments: 85, 90, 88, 85 (Baseline avg ~87.0%)
    record_assessment("STU9902", "CS101", "Assignment", 85, 100, recorded_date="2026-01-10", db_path=temp_db)
    record_assessment("STU9902", "CS101", "Quiz", 90, 100, recorded_date="2026-01-15", db_path=temp_db)
    record_assessment("STU9902", "CS101", "Assignment", 88, 100, recorded_date="2026-01-20", db_path=temp_db)
    record_assessment("STU9902", "CS101", "Quiz", 85, 100, recorded_date="2026-01-25", db_path=temp_db)

    # 3 Recent assessments: 65, 60, 68 (Recent avg ~64.3%, drop ~22.7%)
    record_assessment("STU9902", "CS101", "Assignment", 65, 100, recorded_date="2026-02-05", db_path=temp_db)
    record_assessment("STU9902", "CS101", "Quiz", 60, 100, recorded_date="2026-02-10", db_path=temp_db)
    record_assessment("STU9902", "CS101", "Lab", 68, 100, recorded_date="2026-02-15", db_path=temp_db)

    result = detect_early_warnings("STU9902", db_path=temp_db, score_drop_threshold=12.0)

    assert result["has_warnings"] is True
    assert result["assessment_analysis"]["trend"] == "Declining"
    assert result["assessment_analysis"]["score_drop_pct"] > 12.0

    score_signals = [s for s in result["signals"] if s["code"] == "SCORE_DROP_ALERT"]
    assert len(score_signals) == 1
    assert "Score Drop" in score_signals[0]["title"]
    assert len(result["recommendations"]) > 0


def test_detect_early_warnings_attendance_deficit_and_drop(temp_db):
    """Verify flagging when attendance drops below 75% statutory requirement and has sharp recent drop."""
    add_student("STU9903", "Charlie Davis", "Computer Science", 3, db_path=temp_db)
    add_subject("CS101", "Programming", "Computer Science", 3, db_path=temp_db)

    # Baseline 6 sessions: 6 Present (100%)
    for i in range(1, 7):
        date_str = f"2026-01-{i:02d}"
        record_attendance("STU9903", "CS101", "Present", session_date=date_str, db_path=temp_db)

    # Recent 5 sessions: 5 Absent (0%)
    # Overall attendance = 6/11 = 54.5% (<75%), recent drop = 100% - 0% = 100% (>15%)
    for i in range(8, 13):
        date_str = f"2026-01-{i:02d}"
        record_attendance("STU9903", "CS101", "Absent", session_date=date_str, db_path=temp_db)

    result = detect_early_warnings("STU9903", db_path=temp_db)

    assert result["has_warnings"] is True
    assert result["warning_level"] in ("Yellow", "Red")
    assert result["attendance_analysis"]["overall_attendance_pct"] < 75.0
    assert result["attendance_analysis"]["attendance_drop_pct"] > 15.0

    codes = [s["code"] for s in result["signals"]]
    assert "ATTENDANCE_STATUTORY_DEFICIT" in codes
    assert "RECENT_ATTENDANCE_DROP" in codes


def test_detect_early_warnings_invalid_student_id():
    """Verify ValueError is raised on invalid student_id."""
    with pytest.raises(ValueError):
        detect_early_warnings("")
    with pytest.raises(ValueError):
        detect_early_warnings("   ")


def test_scan_cohort_early_warnings(temp_db):
    """Verify scanning cohort aggregates alerts and prioritizes at-risk students."""
    add_student("STU9910", "Good Student", "CS", 1, db_path=temp_db)
    add_student("STU9911", "At Risk Student", "CS", 1, db_path=temp_db)
    add_subject("CS101", "Intro", "CS", 1, db_path=temp_db)

    # Student 1: 100% attendance, consistent scores
    for i in range(1, 8):
        record_attendance("STU9910", "CS101", "Present", session_date=f"2026-01-{i:02d}", db_path=temp_db)
    for i in range(1, 5):
        record_assessment("STU9910", "CS101", "Quiz", 90, 100, recorded_date=f"2026-01-{i:02d}", db_path=temp_db)

    # Student 2: Absent all sessions, low attendance
    for i in range(1, 8):
        record_attendance("STU9911", "CS101", "Absent", session_date=f"2026-01-{i:02d}", db_path=temp_db)

    cohort = scan_cohort_early_warnings(db_path=temp_db)
    assert len(cohort) == 2
    # At-risk student should be prioritized at the top (Red/Yellow before Green)
    assert cohort[0]["student_id"] == "STU9911"
    assert cohort[0]["has_warnings"] is True
    assert cohort[1]["student_id"] == "STU9910"
    assert cohort[1]["has_warnings"] is False
