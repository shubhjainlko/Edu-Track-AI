"""
test_student_manager.py - Unit & Integration Tests for Edu Track AI Student Management.

Tests CRUD operations, duplicate handling, parameterization, filtering, and deletion
using an isolated temporary SQLite database fixture (`tmp_path`).
"""

import sys
from pathlib import Path
import pytest

# Ensure student-performance-ai package is on sys.path
_pkg_root = Path(__file__).resolve().parent.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from src.db import (
    init_db,
    add_student,
    get_student_by_id,
    get_all_students,
    search_students,
    filter_students,
    update_student,
    delete_student,
    DuplicateStudentError,
    ValidationError
)


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    """Fixture providing a cleanly initialized isolated SQLite database path."""
    db_file = tmp_path / "test_edutrack.db"
    init_db(db_file)
    return db_file


def test_add_student_success(temp_db: Path):
    """Verify that adding a student succeeds and records correct profile data."""
    row_id = add_student(
        student_id="STU1001",
        full_name="Aarav Sharma",
        department="Computer Science",
        semester=4,
        email="aarav.sharma@example.edu",
        enrollment_year=2023,
        db_path=temp_db
    )
    assert row_id > 0

    student = get_student_by_id("STU1001", db_path=temp_db)
    assert student is not None
    assert student["student_id"] == "STU1001"
    assert student["full_name"] == "Aarav Sharma"
    assert student["department"] == "Computer Science"
    assert student["semester"] == 4
    assert student["email"] == "aarav.sharma@example.edu"
    assert student["status"] == "Active"


def test_add_student_rejects_duplicate_id(temp_db: Path):
    """Verify that inserting duplicate student_id raises DuplicateStudentError."""
    add_student(
        student_id="STU1001",
        full_name="Original Name",
        department="Computer Science",
        semester=1,
        db_path=temp_db
    )

    with pytest.raises(DuplicateStudentError) as exc_info:
        add_student(
            student_id="STU1001",
            full_name="Duplicate Attempt",
            department="Data Science",
            semester=2,
            db_path=temp_db
        )
    assert "already exists" in str(exc_info.value)


def test_add_student_validations(temp_db: Path):
    """Verify validation errors on missing required fields or invalid semester."""
    with pytest.raises(ValidationError):
        add_student(student_id="", full_name="Name", department="CS", semester=1, db_path=temp_db)

    with pytest.raises(ValidationError):
        add_student(student_id="STU999", full_name="   ", department="CS", semester=1, db_path=temp_db)

    with pytest.raises(ValidationError):
        add_student(student_id="STU999", full_name="Name", department="", semester=1, db_path=temp_db)

    with pytest.raises(ValidationError):
        add_student(student_id="STU999", full_name="Name", department="CS", semester=0, db_path=temp_db)


def test_search_students_by_id_and_name(temp_db: Path):
    """Verify case-insensitive search by student_id and name substrings."""
    add_student(student_id="STU2001", full_name="Priya Patel", department="Data Science", semester=3, db_path=temp_db)
    add_student(student_id="STU2002", full_name="Rohan Verma", department="Computer Science", semester=5, db_path=temp_db)

    # Search by lower ID
    res_id = search_students("stu2001", db_path=temp_db)
    assert len(res_id) == 1
    assert res_id[0]["student_id"] == "STU2001"

    # Search by name substring
    res_name = search_students("verma", db_path=temp_db)
    assert len(res_name) == 1
    assert res_name[0]["full_name"] == "Rohan Verma"

    # Empty and non-matching query
    assert search_students("", db_path=temp_db) == []
    assert search_students("nonexistent_pattern", db_path=temp_db) == []


def test_filter_students(temp_db: Path):
    """Verify filtering students by department, semester, and combined query."""
    add_student(student_id="STU3001", full_name="Ananya Gupta", department="Data Science", semester=3, db_path=temp_db)
    add_student(student_id="STU3002", full_name="Arjun Patel", department="Data Science", semester=5, db_path=temp_db)
    add_student(student_id="STU3003", full_name="Manish Iyer", department="Computer Science", semester=3, db_path=temp_db)

    # Filter by department
    ds = filter_students(department="Data Science", db_path=temp_db)
    assert len(ds) == 2
    assert {s["student_id"] for s in ds} == {"STU3001", "STU3002"}

    # Filter by semester
    sem3 = filter_students(semester=3, db_path=temp_db)
    assert len(sem3) == 2
    assert {s["student_id"] for s in sem3} == {"STU3001", "STU3003"}

    # Combined: department + semester
    combined = filter_students(department="Data Science", semester=3, db_path=temp_db)
    assert len(combined) == 1
    assert combined[0]["student_id"] == "STU3001"

    # Combined with search query
    filtered_query = filter_students(department="Data Science", query="arjun", db_path=temp_db)
    assert len(filtered_query) == 1
    assert filtered_query[0]["student_id"] == "STU3002"


def test_update_student_semester_and_department(temp_db: Path):
    """Verify updating student semester, department, and other profile fields."""
    add_student(
        student_id="STU4001",
        full_name="Kavya Nair",
        department="Information Technology",
        semester=2,
        db_path=temp_db
    )

    success = update_student(
        "STU4001",
        department="Computer Science",
        semester=3,
        status="Active",
        db_path=temp_db
    )
    assert success is True

    updated = get_student_by_id("STU4001", db_path=temp_db)
    assert updated is not None
    assert updated["department"] == "Computer Science"
    assert updated["semester"] == 3

    # Updating non-existent student returns False
    assert update_student("STU99999", semester=5, db_path=temp_db) is False

    # Invalid update field raises ValidationError
    with pytest.raises(ValidationError):
        update_student("STU4001", invalid_field="value", db_path=temp_db)


def test_delete_student(temp_db: Path):
    """Verify deleting a student record and confirmation flags."""
    add_student(
        student_id="STU5001",
        full_name="Vikram Singh",
        department="Mechanical Engineering",
        semester=6,
        db_path=temp_db
    )

    # First delete returns True
    deleted = delete_student("STU5001", db_path=temp_db)
    assert deleted is True

    # Record no longer exists
    assert get_student_by_id("STU5001", db_path=temp_db) is None

    # Second delete on already deleted student returns False
    assert delete_student("STU5001", db_path=temp_db) is False

    # Deleting with empty student_id raises ValidationError
    with pytest.raises(ValidationError):
        delete_student("", db_path=temp_db)


def test_extended_schema_and_foreign_keys(temp_db: Path):
    """Verify subjects, academic_records, and attendance_records foreign key constraints."""
    import sqlite3
    from src.db import get_connection

    # Test idempotence by re-running init_db
    init_db(temp_db)

    with get_connection(temp_db) as conn:
        # Check all 4 tables exist
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
        tables = {row["name"] for row in cursor.fetchall()}
        assert {"students", "subjects", "academic_records", "attendance_records"}.issubset(tables)

        # 1. Insert valid student & subject
        conn.execute(
            """
            INSERT INTO students (student_id, full_name, department, semester)
            VALUES ('STU8001', 'Test Student', 'Computer Science', 3);
            """
        )
        conn.execute(
            """
            INSERT INTO subjects (subject_code, subject_name, department, semester, max_marks, credits)
            VALUES ('CS301', 'Data Structures', 'Computer Science', 3, 100, 4);
            """
        )

        # 2. Insert valid academic and attendance records
        conn.execute(
            """
            INSERT INTO academic_records (student_id, subject_code, topic, assessment_type, marks_obtained, max_marks)
            VALUES ('STU8001', 'CS301', 'Binary Trees', 'Quiz', 88.5, 100);
            """
        )
        conn.execute(
            """
            INSERT INTO attendance_records (student_id, subject_code, session_date, status)
            VALUES ('STU8001', 'CS301', '2026-11-25', 'Present');
            """
        )

    # 3. Foreign key violation on academic_records (invalid student_id)
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(temp_db) as conn:
            conn.execute(
                """
                INSERT INTO academic_records (student_id, subject_code, topic, assessment_type, marks_obtained)
                VALUES ('NON_EXISTENT_STU', 'CS301', 'Topic', 'Quiz', 50);
                """
            )

    # 4. Foreign key violation on academic_records (invalid subject_code)
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(temp_db) as conn:
            conn.execute(
                """
                INSERT INTO academic_records (student_id, subject_code, topic, assessment_type, marks_obtained)
                VALUES ('STU8001', 'INVALID_SUBJ', 'Topic', 'Quiz', 50);
                """
            )

    # 5. Check constraint violation on attendance status
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(temp_db) as conn:
            conn.execute(
                """
                INSERT INTO attendance_records (student_id, subject_code, status)
                VALUES ('STU8001', 'CS301', 'InvalidStatus');
                """
            )

    # 6. Cascade delete on student deletion
    with get_connection(temp_db) as conn:
        conn.execute("DELETE FROM students WHERE student_id = 'STU8001';")
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) AS count FROM academic_records WHERE student_id = 'STU8001';")
        assert cursor.fetchone()["count"] == 0
        cursor.execute("SELECT COUNT(*) AS count FROM attendance_records WHERE student_id = 'STU8001';")
        assert cursor.fetchone()["count"] == 0
