"""
student_manager.py - High-Level Student Domain Management for Edu Track AI.

Provides validated student CRUD operations, duplicate handling, search capabilities,
and clean data exports (list of dicts or Pandas DataFrames).
"""

import sys
from pathlib import Path
from typing import Optional, Union, Dict, Any, List
import sqlite3

# Ensure project root is in sys.path for direct script execution
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

try:
    from src.db import get_db_connection, get_db_path, init_db
except ImportError:
    from db import get_db_connection, get_db_path, init_db


class StudentManagerError(Exception):
    """Base exception for student manager operations."""
    pass


class ValidationError(StudentManagerError, ValueError):
    """Raised when required student profile fields are missing or invalid."""
    pass


class DuplicateStudentError(StudentManagerError, ValueError):
    """Raised when attempting to add a student whose student_id already exists."""
    pass


def add_student(
    student_id: str,
    full_name: str,
    department: str,
    semester: int,
    email: Optional[str] = None,
    enrollment_year: Optional[int] = None,
    status: str = "Active",
    db_path: Optional[Union[str, Path]] = None
) -> int:
    """
    Validate required student attributes and insert a new student record.

    Args:
        student_id: Unique natural identifier (e.g., 'STU1050'). Cannot be blank.
        full_name: Full demographic name of the student. Cannot be blank.
        department: Academic department or discipline. Cannot be blank.
        semester: Current academic semester (must be a positive integer, typically 1-8).
        email: Optional email address.
        enrollment_year: Optional admission/enrollment year (e.g., 2023).
        status: Enrollment status ('Active', 'Inactive', 'Graduated', 'Suspended').
        db_path: Optional custom path to SQLite database.

    Returns:
        int: The database row ID (`id`) of the newly created student record.

    Raises:
        ValidationError: If any required fields are missing, empty, or of invalid type/range.
        DuplicateStudentError: If a student with the given `student_id` already exists.
    """
    # 1. Validation of required fields
    if not student_id or not str(student_id).strip():
        raise ValidationError("Field 'student_id' is required and cannot be empty.")
    student_id_clean = str(student_id).strip()

    if not full_name or not str(full_name).strip():
        raise ValidationError("Field 'full_name' is required and cannot be empty.")
    full_name_clean = str(full_name).strip()

    if not department or not str(department).strip():
        raise ValidationError("Field 'department' is required and cannot be empty.")
    department_clean = str(department).strip()

    try:
        semester_int = int(semester)
        if semester_int < 1:
            raise ValueError()
    except (TypeError, ValueError):
        raise ValidationError("Field 'semester' must be a positive integer (e.g., 1 to 8).")

    allowed_statuses = {"Active", "Inactive", "Graduated", "Suspended"}
    status_clean = str(status).strip() if status else "Active"
    if status_clean not in allowed_statuses:
        raise ValidationError(f"Field 'status' must be one of {allowed_statuses}. Got: '{status_clean}'")

    email_clean = str(email).strip() if email else None
    enrollment_year_int = int(enrollment_year) if enrollment_year is not None else None

    # Ensure database schema is initialized
    init_db(db_path)

    insert_sql = """
    INSERT INTO students (
        student_id, full_name, email, department, semester, enrollment_year, status
    ) VALUES (
        ?, ?, ?, ?, ?, ?, ?
    );
    """

    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                insert_sql,
                (student_id_clean, full_name_clean, email_clean, department_clean, semester_int, enrollment_year_int, status_clean)
            )
            return cursor.lastrowid
    except sqlite3.IntegrityError as err:
        error_msg = str(err)
        if "UNIQUE constraint failed: students.student_id" in error_msg or "UNIQUE constraint" in error_msg:
            raise DuplicateStudentError(f"A student with student_id '{student_id_clean}' already exists.") from err
        raise StudentManagerError(f"Database integrity error: {err}") from err


def get_all_students(
    as_dataframe: bool = False,
    db_path: Optional[Union[str, Path]] = None
) -> Union[List[Dict[str, Any]], Any]:
    """
    Retrieve all registered student records ordered by natural student ID.

    Args:
        as_dataframe: If True, attempts to return the dataset as a Pandas DataFrame.
                      If pandas is not installed, falls back to a list of dicts.
        db_path: Optional custom path to SQLite database.

    Returns:
        Union[List[Dict[str, Any]], pd.DataFrame]: List of student profile dictionaries
        or a Pandas DataFrame if `as_dataframe=True`.
    """
    init_db(db_path)

    query_sql = """
    SELECT id, student_id, full_name, email, department, semester, enrollment_year, status, created_at, updated_at
    FROM students
    ORDER BY student_id ASC;
    """

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(query_sql)
        rows = [dict(row) for row in cursor.fetchall()]

    if as_dataframe:
        try:
            import pandas as pd
            return pd.DataFrame(rows)
        except ImportError:
            # Clean fallback if pandas is not yet installed in the current environment
            return rows

    return rows


def search_students(
    query: str,
    db_path: Optional[Union[str, Path]] = None
) -> List[Dict[str, Any]]:
    """
    Search student profiles case-insensitively across `student_id` or `full_name`.

    Args:
        query: Search keyword or substring to match against ID or name.
        db_path: Optional custom path to SQLite database.

    Returns:
        List[Dict[str, Any]]: List of matching student records. Returns empty list if query is blank.
    """
    if not query or not str(query).strip():
        return []

    init_db(db_path)
    search_term = f"%{str(query).strip()}%"

    search_sql = """
    SELECT id, student_id, full_name, email, department, semester, enrollment_year, status, created_at, updated_at
    FROM students
    WHERE student_id LIKE ? OR full_name LIKE ?
    ORDER BY student_id ASC;
    """

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(search_sql, (search_term, search_term))
        return [dict(row) for row in cursor.fetchall()]


def filter_students(
    department: Optional[str] = None,
    semester: Optional[Union[int, str]] = None,
    query: Optional[str] = None,
    status: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None
) -> List[Dict[str, Any]]:
    """
    Filter student profiles by combining department, semester, and text search filters.
    All filters are parameterized to prevent SQL injection.

    Args:
        department: Optional department name to match exactly.
        semester: Optional semester integer to match.
        query: Optional text search substring matched against student_id or full_name.
        status: Optional status string (e.g., 'Active'). None skips status filtering.
        db_path: Optional custom database path.

    Returns:
        List[Dict[str, Any]]: Matching student records.
    """
    init_db(db_path)
    conditions: List[str] = []
    params: List[Any] = []

    if department and str(department).strip():
        conditions.append("department = ?")
        params.append(str(department).strip())

    if semester is not None and str(semester).strip():
        try:
            sem_int = int(semester)
            conditions.append("semester = ?")
            params.append(sem_int)
        except ValueError:
            raise ValidationError(f"Invalid semester filter: '{semester}' must be an integer.")

    if query and str(query).strip():
        search_pattern = f"%{str(query).strip()}%"
        conditions.append("(student_id LIKE ? OR full_name LIKE ?)")
        params.extend([search_pattern, search_pattern])

    if status and str(status).strip():
        conditions.append("status = ?")
        params.append(str(status).strip())

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
    SELECT id, student_id, full_name, email, department, semester, enrollment_year, status, created_at, updated_at
    FROM students
    {where_clause}
    ORDER BY student_id ASC;
    """

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, params)
        return [dict(row) for row in cursor.fetchall()]


ALLOWED_UPDATE_FIELDS = {"full_name", "email", "department", "semester", "status", "enrollment_year"}


def update_student(
    student_id: str,
    db_path: Optional[Union[str, Path]] = None,
    **updates: Any
) -> bool:
    """
    Update profile fields for an existing student and refresh the `updated_at` timestamp.
    All parameters are strictly parameterized to prevent SQL injection.

    Args:
        student_id: Natural student ID of the record to update.
        db_path: Optional custom database path.
        **updates: Field-value pairs to update (allowed: full_name, email, department, semester, status, enrollment_year).

    Returns:
        bool: True if a record was updated, False if no student with student_id was found.

    Raises:
        ValidationError: If student_id is empty, no valid fields are provided, or values fail validation.
    """
    if not student_id or not str(student_id).strip():
        raise ValidationError("Field 'student_id' is required to update a student.")
    clean_id = str(student_id).strip()

    if not updates:
        raise ValidationError("No update fields provided.")

    invalid_fields = set(updates.keys()) - ALLOWED_UPDATE_FIELDS
    if invalid_fields:
        raise ValidationError(f"Invalid update fields: {invalid_fields}. Allowed fields: {ALLOWED_UPDATE_FIELDS}")

    assignments: List[str] = []
    params: List[Any] = []

    if "full_name" in updates:
        val = str(updates["full_name"]).strip() if updates["full_name"] else ""
        if not val:
            raise ValidationError("Field 'full_name' cannot be empty.")
        assignments.append("full_name = ?")
        params.append(val)

    if "email" in updates:
        val = str(updates["email"]).strip() if updates["email"] else None
        assignments.append("email = ?")
        params.append(val)

    if "department" in updates:
        val = str(updates["department"]).strip() if updates["department"] else ""
        if not val:
            raise ValidationError("Field 'department' cannot be empty.")
        assignments.append("department = ?")
        params.append(val)

    if "semester" in updates:
        try:
            val = int(updates["semester"])
            if val < 1:
                raise ValueError()
        except (TypeError, ValueError):
            raise ValidationError("Field 'semester' must be a positive integer.")
        assignments.append("semester = ?")
        params.append(val)

    if "status" in updates:
        val = str(updates["status"]).strip() if updates["status"] else ""
        allowed_statuses = {"Active", "Inactive", "Graduated", "Suspended"}
        if val not in allowed_statuses:
            raise ValidationError(f"Field 'status' must be one of {allowed_statuses}. Got: '{val}'")
        assignments.append("status = ?")
        params.append(val)

    if "enrollment_year" in updates:
        val = int(updates["enrollment_year"]) if updates["enrollment_year"] is not None else None
        assignments.append("enrollment_year = ?")
        params.append(val)

    assignments.append("updated_at = CURRENT_TIMESTAMP")
    params.append(clean_id)

    set_clause = ", ".join(assignments)
    sql = f"UPDATE students SET {set_clause} WHERE student_id = ?;"

    init_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, params)
        return cursor.rowcount > 0


def delete_student(
    student_id: str,
    db_path: Optional[Union[str, Path]] = None
) -> bool:
    """
    Delete a student record by student_id.

    Args:
        student_id: Unique natural identifier of the student to remove.
        db_path: Optional custom database path.

    Returns:
        bool: True if a row was deleted, False if no student matched student_id.

    Raises:
        ValidationError: If student_id is empty or blank.
    """
    if not student_id or not str(student_id).strip():
        raise ValidationError("Field 'student_id' is required to delete a student.")
    clean_id = str(student_id).strip()

    init_db(db_path)
    sql = "DELETE FROM students WHERE student_id = ?;"

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, (clean_id,))
        return cursor.rowcount > 0


def seed_students_from_csv(
    csv_path: Union[str, Path] = "dataset/students.csv",
    db_path: Optional[Union[str, Path]] = None
) -> Dict[str, int]:
    """
    Read unique student profiles from students.csv and insert them into the
    SQLite students table. Operates idempotently without creating duplicate records
    if executed multiple times.

    Args:
        csv_path: Path to dataset CSV file. Defaults to 'dataset/students.csv'.
        db_path: Optional custom path to SQLite database.

    Returns:
        Dict[str, int]: Summary stats with 'total_processed', 'newly_inserted',
                        and 'existing_total' in database.
    """
    import csv

    # Resolve CSV path
    resolved_csv = Path(csv_path)
    if not resolved_csv.is_file():
        # Fallback to project root / dataset / students.csv
        candidate = Path(__file__).resolve().parent.parent / csv_path
        if candidate.is_file():
            resolved_csv = candidate
        else:
            raise FileNotFoundError(f"Student CSV dataset not found at: {csv_path} or {candidate}")

    init_db(db_path)

    # Read unique student profiles from CSV
    unique_students: Dict[str, Dict[str, Any]] = {}
    with open(resolved_csv, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = row.get("student_id", "").strip()
            if not sid or sid in unique_students:
                continue

            # Support both 'name' and 'full_name' column conventions
            full_name = (row.get("name") or row.get("full_name", "")).strip()
            department = row.get("department", "General Studies").strip()
            try:
                semester = int(row.get("semester", 1))
            except (ValueError, TypeError):
                semester = 1

            # Synthesize clean email from name
            parts = full_name.lower().split()
            email = f"{parts[0]}.{parts[-1]}@univ.edu" if len(parts) >= 2 else f"{sid.lower()}@univ.edu"

            # Estimate enrollment year (assuming current year 2024 and 2 semesters per year)
            enrollment_year = 2024 - max(0, (semester - 1) // 2)

            unique_students[sid] = {
                "student_id": sid,
                "full_name": full_name,
                "email": email,
                "department": department,
                "semester": semester,
                "enrollment_year": enrollment_year,
                "status": "Active"
            }

    # Idempotent upsert SQL query
    insert_sql = """
    INSERT INTO students (
        student_id, full_name, email, department, semester, enrollment_year, status
    ) VALUES (
        :student_id, :full_name, :email, :department, :semester, :enrollment_year, :status
    )
    ON CONFLICT(student_id) DO UPDATE SET
        full_name = excluded.full_name,
        department = excluded.department,
        semester = excluded.semester,
        email = COALESCE(excluded.email, students.email),
        updated_at = CURRENT_TIMESTAMP;
    """

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.executemany(insert_sql, list(unique_students.values()))
        newly_inserted = cursor.rowcount

        # Get total student count
        cursor.execute("SELECT COUNT(*) AS total FROM students;")
        total_count = cursor.fetchone()["total"]

    return {
        "total_processed": len(unique_students),
        "newly_inserted": newly_inserted,
        "existing_total": total_count
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Seed Edu Track AI SQLite students table from CSV.")
    parser.add_argument("--csv", default="dataset/students.csv", help="Path to students.csv")
    parser.add_argument("--db", default=None, help="Path to SQLite edutrack.db")
    args = parser.parse_args()

    stats = seed_students_from_csv(csv_path=args.csv, db_path=args.db)
    print("=" * 50)
    print("Edu Track AI - Student Database Seeder")
    print("=" * 50)
    print(f" - CSV Source: {args.csv}")
    print(f" - Unique Student Profiles in CSV: {stats['total_processed']}")
    print(f" - Rows Processed / Inserted:     {stats['newly_inserted']}")
    print(f" - Total Students in Database:     {stats['existing_total']}")
    print("=" * 50)
    print("Database seeding completed successfully.")

