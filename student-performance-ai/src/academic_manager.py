"""
academic_manager.py - Academic Curriculum, Assessment & Attendance Management.

Manages subject catalogs, student assessment telemetry, and individual/bulk
attendance logging with strict validation, range checking, and descriptive error handling.
"""

import sys
from pathlib import Path
from typing import Optional, Union, Dict, Any, List

# Ensure project root is in sys.path
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

try:
    from src.db import DB_INTEGRITY_ERRORS, get_connection, init_db, is_unique_constraint_error, rows_to_dicts
except ImportError:
    from db import DB_INTEGRITY_ERRORS, get_connection, init_db, is_unique_constraint_error, rows_to_dicts


class AcademicManagerError(Exception):
    """Base exception for academic management errors."""
    pass


class ValidationError(AcademicManagerError, ValueError):
    """Raised when provided assessment, attendance, or subject inputs fail validation."""
    pass


class DuplicateSubjectError(AcademicManagerError, ValueError):
    """Raised when attempting to add a subject with an existing subject_code."""
    pass


class StudentNotFoundError(AcademicManagerError, KeyError):
    """Raised when an operation references an unknown or non-existent student_id."""
    pass


class SubjectNotFoundError(AcademicManagerError, KeyError):
    """Raised when an operation references an unknown or non-existent subject_code."""
    pass


ALLOWED_ASSESSMENT_TYPES = {
    "Quiz", "Assignment", "Midterm", "Final", "Project", "Lab",
    "Mid-Sem", "End-Sem", "CCA",
}
ALLOWED_ATTENDANCE_STATUSES = {"Present", "Absent", "Late"}


def _verify_student_exists(conn: Any, student_id: str) -> None:
    """Helper to verify student_id exists in students table."""
    cursor = conn.cursor()
    cursor.execute("SELECT 1 FROM students WHERE student_id = ? LIMIT 1;", (student_id,))
    if not cursor.fetchone():
        raise StudentNotFoundError(f"Student with ID '{student_id}' does not exist in the database.")


def _verify_subject_exists(conn: Any, subject_code: str) -> None:
    """Helper to verify subject_code exists in subjects table."""
    cursor = conn.cursor()
    cursor.execute("SELECT 1 FROM subjects WHERE subject_code = ? LIMIT 1;", (subject_code,))
    if not cursor.fetchone():
        raise SubjectNotFoundError(f"Subject with code '{subject_code}' does not exist in the database.")


def add_subject(
    subject_code: str,
    subject_name: str,
    department: str,
    semester: int,
    max_marks: float = 100.0,
    credits: int = 4,
    db_path: Optional[Union[str, Path]] = None
) -> int:
    """
    Register a new subject in the curriculum catalog.

    Args:
        subject_code: Unique code (e.g., 'CS101', 'MATH202').
        subject_name: Descriptive title of the course.
        department: Academic department offering the course.
        semester: Academic semester (1-12).
        max_marks: Maximum baseline marks (default 100.0).
        credits: Academic credits awarded (default 4).
        db_path: Optional custom path to SQLite database.

    Returns:
        int: Database row ID of the inserted subject.

    Raises:
        ValidationError: If any fields fail validation or semester is out of bounds.
        DuplicateSubjectError: If subject_code is already registered.
    """
    if not subject_code or not str(subject_code).strip():
        raise ValidationError("Field 'subject_code' is required and cannot be blank.")
    code_clean = str(subject_code).strip().upper()

    if not subject_name or not str(subject_name).strip():
        raise ValidationError("Field 'subject_name' is required and cannot be blank.")
    name_clean = str(subject_name).strip()

    if not department or not str(department).strip():
        raise ValidationError("Field 'department' is required and cannot be blank.")
    dept_clean = str(department).strip()

    try:
        sem_int = int(semester)
        if not (1 <= sem_int <= 12):
            raise ValueError()
    except (TypeError, ValueError):
        raise ValidationError(f"Field 'semester' must be an integer between 1 and 12. Got: {semester}")

    try:
        max_marks_float = float(max_marks)
        if max_marks_float <= 0:
            raise ValueError()
    except (TypeError, ValueError):
        raise ValidationError(f"Field 'max_marks' must be a positive number. Got: {max_marks}")

    try:
        credits_int = int(credits)
        if credits_int <= 0:
            raise ValueError()
    except (TypeError, ValueError):
        raise ValidationError(f"Field 'credits' must be a positive integer. Got: {credits}")

    init_db(db_path)
    sql = """
    INSERT INTO subjects (subject_code, subject_name, department, semester, max_marks, credits)
    VALUES (?, ?, ?, ?, ?, ?);
    """

    try:
        with get_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (code_clean, name_clean, dept_clean, sem_int, max_marks_float, credits_int))
            return cursor.lastrowid
    except DB_INTEGRITY_ERRORS as err:
        if is_unique_constraint_error(err):
            raise DuplicateSubjectError(f"Subject with code '{code_clean}' already exists.") from err
        raise AcademicManagerError(f"Database error: {err}") from err


def list_subjects(
    department: Optional[str] = None,
    semester: Optional[Union[int, str]] = None,
    db_path: Optional[Union[str, Path]] = None
) -> List[Dict[str, Any]]:
    """
    List registered subjects filtered by department and/or semester.

    Args:
        department: Optional department filter.
        semester: Optional semester filter.
        db_path: Optional custom path to SQLite database.

    Returns:
        List[Dict[str, Any]]: List of matching subject dictionaries.
    """
    init_db(db_path)
    conditions = []
    params = []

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

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
    SELECT id, subject_code, subject_name, department, semester, max_marks, credits, created_at
    FROM subjects
    {where_clause}
    ORDER BY semester ASC, subject_code ASC;
    """

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, params)
        return rows_to_dicts(cursor)


def record_assessment(
    student_id: str,
    subject_code: str,
    assessment_type: str,
    marks_obtained: float,
    max_marks: float = 100.0,
    topic: Optional[str] = None,
    recorded_date: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None
) -> int:
    """
    Record an assessment score with validation that student & subject exist,
    and 0 <= marks_obtained <= max_marks.

    Args:
        student_id: Valid student identifier (e.g., 'STU1001').
        subject_code: Valid subject code (e.g., 'CS301').
        assessment_type: Category ('Quiz', 'Assignment', 'Midterm', 'Final', 'Project', 'Lab').
        marks_obtained: Continuous score achieved.
        max_marks: Total score baseline (default 100.0).
        topic: Specific syllabus concept/topic tested (e.g., 'Binary Trees').
        recorded_date: Optional ISO date string (YYYY-MM-DD). Defaults to CURRENT_DATE.
        db_path: Optional custom database path.

    Returns:
        int: Inserted row ID in academic_records.

    Raises:
        StudentNotFoundError: If student_id is not in students table.
        SubjectNotFoundError: If subject_code is not in subjects table.
        ValidationError: If marks are out of bounds or assessment_type is invalid.
    """
    if not student_id or not str(student_id).strip():
        raise ValidationError("Field 'student_id' cannot be blank.")
    sid_clean = str(student_id).strip()

    if not subject_code or not str(subject_code).strip():
        raise ValidationError("Field 'subject_code' cannot be blank.")
    code_clean = str(subject_code).strip().upper()

    type_clean = str(assessment_type).strip() if assessment_type else ""
    if type_clean not in ALLOWED_ASSESSMENT_TYPES:
        raise ValidationError(
            f"Invalid assessment_type '{type_clean}'. Allowed: {sorted(ALLOWED_ASSESSMENT_TYPES)}"
        )

    try:
        max_m = float(max_marks)
        if max_m <= 0:
            raise ValueError()
    except (TypeError, ValueError):
        raise ValidationError(f"Field 'max_marks' must be greater than 0. Got: {max_marks}")

    try:
        obtained = float(marks_obtained)
    except (TypeError, ValueError):
        raise ValidationError(f"Field 'marks_obtained' must be a numeric value. Got: {marks_obtained}")

    if not (0.0 <= obtained <= max_m):
        raise ValidationError(
            f"Score out of range: marks_obtained ({obtained}) must be between 0.0 and max_marks ({max_m})."
        )

    init_db(db_path)
    topic_clean = str(topic).strip() if topic else None
    date_clean = str(recorded_date).strip() if recorded_date else None

    sql = """
    INSERT INTO academic_records (
        student_id, subject_code, topic, assessment_type, marks_obtained, max_marks, recorded_date
    ) VALUES (
        ?, ?, ?, ?, ?, ?, COALESCE(?, CURRENT_DATE)
    );
    """

    with get_connection(db_path) as conn:
        _verify_student_exists(conn, sid_clean)
        _verify_subject_exists(conn, code_clean)
        cursor = conn.cursor()
        cursor.execute(sql, (sid_clean, code_clean, topic_clean, type_clean, obtained, max_m, date_clean))
        return cursor.lastrowid


def record_attendance(
    student_id: str,
    subject_code: str,
    status: str,
    session_date: Optional[str] = None,
    section: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
    actor_username: Optional[str] = None,
    actor_role: Optional[str] = None,
) -> int:
    """
    Record attendance for a single student in a specific subject.

    Args:
        student_id: Valid student identifier.
        subject_code: Valid subject code.
        status: Attendance status ('Present', 'Absent', 'Late').
        session_date: Optional ISO date (YYYY-MM-DD). Defaults to CURRENT_DATE.
        db_path: Optional custom database path.

    Returns:
        int: Inserted row ID in attendance_records.

    Raises:
        StudentNotFoundError: If student_id is not recognized.
        SubjectNotFoundError: If subject_code is not recognized.
        ValidationError: If status is not in ('Present', 'Absent', 'Late').
    """
    if not student_id or not str(student_id).strip():
        raise ValidationError("Field 'student_id' cannot be blank.")
    sid_clean = str(student_id).strip()

    if not subject_code or not str(subject_code).strip():
        raise ValidationError("Field 'subject_code' cannot be blank.")
    code_clean = str(subject_code).strip().upper()

    status_clean = str(status).strip() if status else ""
    if status_clean not in ALLOWED_ATTENDANCE_STATUSES:
        raise ValidationError(
            f"Invalid attendance status '{status_clean}'. Allowed: {sorted(ALLOWED_ATTENDANCE_STATUSES)}"
        )

    init_db(db_path)
    date_clean = str(session_date).strip() if session_date else None
    section_clean = str(section).strip() if section and str(section).strip() else None

    sql = """
    INSERT INTO attendance_records (student_id, subject_code, section, session_date, status)
    VALUES (?, ?, ?, COALESCE(?, CURRENT_DATE), ?);
    """

    with get_connection(db_path) as conn:
        _verify_student_exists(conn, sid_clean)
        _verify_subject_exists(conn, code_clean)
        cursor = conn.cursor()
        cursor.execute(sql, (sid_clean, code_clean, section_clean, date_clean, status_clean))
        row_id = cursor.lastrowid
        conn.execute(
            """
            INSERT INTO audit_logs (actor_username, actor_role, action, target, details)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(actor_username or "system"),
                str(actor_role or "Faculty"),
                "Record Attendance",
                sid_clean,
                f"{code_clean} | {status_clean} ({date_clean or 'today'})",
            ),
        )
        return row_id


def bulk_record_attendance(
    entries: List[Dict[str, Any]],
    session_date: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None
) -> int:
    """
    Record attendance for a class cohort in a single transactional batch.

    Args:
        entries: List of dictionaries with keys:
                 - 'student_id' (str)
                 - 'subject_code' (str)
                 - 'status' ('Present' | 'Absent' | 'Late')
                 - optional 'session_date' (str, overrides batch date if provided)
        session_date: Default ISO date (YYYY-MM-DD) for all entries if not specified per entry.
        db_path: Optional custom database path.

    Returns:
        int: Number of attendance records inserted.

    Raises:
        ValidationError: If entries list is empty or any entry has invalid status.
        StudentNotFoundError: If an entry references a non-existent student.
        SubjectNotFoundError: If an entry references a non-existent subject.
    """
    if not entries:
        raise ValidationError("Entries list cannot be empty for bulk attendance logging.")

    init_db(db_path)
    default_date = str(session_date).strip() if session_date else None

    # Pre-validate all entries to fail early before writing to DB
    validated_payloads = []
    for idx, entry in enumerate(entries):
        sid = str(entry.get("student_id", "")).strip()
        code = str(entry.get("subject_code", "")).strip().upper()
        status = str(entry.get("status", "")).strip()
        date_val = str(entry.get("session_date", "")).strip() or default_date

        if not sid:
            raise ValidationError(f"Entry #{idx} is missing required 'student_id'.")
        if not code:
            raise ValidationError(f"Entry #{idx} is missing required 'subject_code'.")
        if status not in ALLOWED_ATTENDANCE_STATUSES:
            raise ValidationError(
                f"Entry #{idx} (Student: {sid}) has invalid status '{status}'. Allowed: {sorted(ALLOWED_ATTENDANCE_STATUSES)}"
            )

        validated_payloads.append((sid, code, date_val, status))

    sql = """
    INSERT INTO attendance_records (student_id, subject_code, session_date, status)
    VALUES (?, ?, COALESCE(?, CURRENT_DATE), ?);
    """

    with get_connection(db_path) as conn:
        # Validate foreign keys
        for sid, code, _, _ in validated_payloads:
            _verify_student_exists(conn, sid)
            _verify_subject_exists(conn, code)

        cursor = conn.cursor()
        cursor.executemany(sql, validated_payloads)
        return cursor.rowcount


def compute_attendance_percentage(present_count: int, late_count: int, total_sessions: int) -> float:
    """Compute weighted attendance percentage treating late sessions as 0.5 effective attendance."""
    if total_sessions <= 0:
        return 0.0
    effective_present = max(0.0, float(present_count)) + (0.5 * max(0.0, float(late_count)))
    pct = (effective_present / float(total_sessions)) * 100.0
    return max(0.0, min(100.0, round(pct, 2)))


def compute_score_percentage(total_obtained: float, total_max: float) -> float:
    """Compute score percentage safely handling zero total_max marks."""
    if total_max <= 0:
        return 0.0
    pct = (float(total_obtained) / float(total_max)) * 100.0
    return max(0.0, min(100.0, round(pct, 2)))


def calculate_attendance_summary(
    student_id: Optional[str] = None,
    subject_code: Optional[str] = None,
    as_dataframe: bool = False,
    db_path: Optional[Union[str, Path]] = None
) -> Union[Dict[str, Any], List[Dict[str, Any]], Any]:
    """
    Calculate attendance summary including total classes, attended count, attendance
    percentage (with Late as 0.5 weight), and low-attendance flag (<75.0%).
    Safely handles division-by-zero when no attendance rows exist.

    Args:
        student_id: Optional student filter.
        subject_code: Optional subject code filter.
        as_dataframe: If True, returns results as a Pandas DataFrame.
        db_path: Optional database path.

    Returns:
        Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]:
            Single summary dictionary if both student_id and subject_code are specified,
            or if student_id is specified (with overall + subject breakdown).
            List of summaries or DataFrame if multiple students/subjects match.
    """
    init_db(db_path)
    conditions = []
    params = []

    if student_id and str(student_id).strip():
        conditions.append("student_id = ?")
        params.append(str(student_id).strip())

    if subject_code and str(subject_code).strip():
        conditions.append("subject_code = ?")
        params.append(str(subject_code).strip().upper())

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    query_sql = f"""
    SELECT
        student_id,
        subject_code,
        COUNT(*) AS total_classes,
        SUM(CASE WHEN status IN ('Present', 'Late') THEN 1 ELSE 0 END) AS attended_count,
        SUM(CASE WHEN status = 'Present' THEN 1 ELSE 0 END) AS present_count,
        SUM(CASE WHEN status = 'Late' THEN 1 ELSE 0 END) AS late_count,
        SUM(CASE WHEN status = 'Absent' THEN 1 ELSE 0 END) AS absent_count
    FROM attendance_records
    {where_clause}
    GROUP BY student_id, subject_code
    ORDER BY student_id ASC, subject_code ASC;
    """

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(query_sql, params)
        rows = rows_to_dicts(cursor)

    summaries = []
    for r in rows:
        total = int(r["total_classes"]) if r["total_classes"] else 0
        present = int(r["present_count"]) if r["present_count"] else 0
        late = int(r["late_count"]) if r["late_count"] else 0
        absent = int(r["absent_count"]) if r["absent_count"] else 0
        attended = int(r["attended_count"]) if r["attended_count"] else 0
        pct = compute_attendance_percentage(present, late, total)

        summaries.append({
            "student_id": r["student_id"],
            "subject_code": r["subject_code"],
            "total_classes": total,
            "attended_count": attended,
            "present_count": present,
            "late_count": late,
            "absent_count": absent,
            "attendance_percentage": pct,
            "is_low_attendance": (pct < 75.0) if total > 0 else False
        })

    # Return single dict if both student_id and subject_code were requested
    if student_id and subject_code:
        if summaries:
            result = summaries[0]
        else:
            # Safe division-by-zero default when no rows exist
            result = {
                "student_id": str(student_id).strip(),
                "subject_code": str(subject_code).strip().upper(),
                "total_classes": 0,
                "attended_count": 0,
                "present_count": 0,
                "late_count": 0,
                "absent_count": 0,
                "attendance_percentage": 0.0,
                "is_low_attendance": False
            }
        return result

    # If single student across all subjects
    if student_id and not subject_code and not as_dataframe:
        total_all = sum(s["total_classes"] for s in summaries)
        attended_all = sum(s["attended_count"] for s in summaries)
        overall_pct = round((attended_all / total_all) * 100.0, 1) if total_all > 0 else 0.0
        return {
            "student_id": str(student_id).strip(),
            "total_classes": total_all,
            "attended_count": attended_all,
            "attendance_percentage": overall_pct,
            "is_low_attendance": (overall_pct < 75.0) if total_all > 0 else False,
            "subjects_breakdown": summaries
        }

    if as_dataframe:
        try:
            import pandas as pd
            return pd.DataFrame(summaries)
        except ImportError:
            return summaries

    return summaries


def calculate_marks_summary(
    student_id: Optional[str] = None,
    subject_code: Optional[str] = None,
    as_dataframe: bool = False,
    db_path: Optional[Union[str, Path]] = None
) -> Union[Dict[str, Any], List[Dict[str, Any]], Any]:
    """
    Calculate marks summary: average percentage score, total marks obtained vs. max marks,
    and breakdowns by assessment_type and topic. Safely handles division-by-zero when
    no assessment rows exist.

    Args:
        student_id: Optional student filter.
        subject_code: Optional subject code filter.
        as_dataframe: If True, returns results as a Pandas DataFrame.
        db_path: Optional database path.

    Returns:
        Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]:
            Summary dictionary or DataFrame with aggregated score analytics and breakdowns.
    """
    init_db(db_path)
    conditions = []
    params = []

    if student_id and str(student_id).strip():
        conditions.append("student_id = ?")
        params.append(str(student_id).strip())

    if subject_code and str(subject_code).strip():
        conditions.append("subject_code = ?")
        params.append(str(subject_code).strip().upper())

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    sql = f"""
    SELECT
        student_id,
        subject_code,
        topic,
        assessment_type,
        marks_obtained,
        max_marks
    FROM academic_records
    {where_clause}
    ORDER BY student_id ASC, subject_code ASC;
    """

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, params)
        records = rows_to_dicts(cursor)

    if not records:
        empty_res = {
            "student_id": str(student_id).strip() if student_id else None,
            "subject_code": str(subject_code).strip().upper() if subject_code else None,
            "total_marks_obtained": 0.0,
            "total_max_marks": 0.0,
            "average_percentage": 0.0,
            "assessment_breakdown": {},
            "topic_breakdown": {}
        }
        if as_dataframe:
            try:
                import pandas as pd
                return pd.DataFrame([empty_res])
            except ImportError:
                return [empty_res]
        return empty_res if (student_id or subject_code) else []

    # Aggregate scores overall and breakdowns
    total_obtained = sum(float(r["marks_obtained"]) for r in records)
    total_max = sum(float(r["max_marks"]) for r in records)
    avg_pct = compute_score_percentage(total_obtained, total_max)

    # Assessment type breakdown
    assessment_breakdown: Dict[str, Dict[str, Any]] = {}
    for r in records:
        atype = r["assessment_type"]
        if atype not in assessment_breakdown:
            assessment_breakdown[atype] = {"count": 0, "marks_obtained": 0.0, "max_marks": 0.0}
        assessment_breakdown[atype]["count"] += 1
        assessment_breakdown[atype]["marks_obtained"] += float(r["marks_obtained"])
        assessment_breakdown[atype]["max_marks"] += float(r["max_marks"])

    for atype, stats in assessment_breakdown.items():
        m_max = stats["max_marks"]
        stats["marks_obtained"] = round(stats["marks_obtained"], 2)
        stats["max_marks"] = round(m_max, 2)
        stats["percentage"] = compute_score_percentage(stats["marks_obtained"], m_max)

    # Topic breakdown
    topic_breakdown: Dict[str, Dict[str, Any]] = {}
    for r in records:
        top = r["topic"] or "General"
        if top not in topic_breakdown:
            topic_breakdown[top] = {"count": 0, "marks_obtained": 0.0, "max_marks": 0.0}
        topic_breakdown[top]["count"] += 1
        topic_breakdown[top]["marks_obtained"] += float(r["marks_obtained"])
        topic_breakdown[top]["max_marks"] += float(r["max_marks"])

    for top, stats in topic_breakdown.items():
        m_max = stats["max_marks"]
        stats["marks_obtained"] = round(stats["marks_obtained"], 2)
        stats["max_marks"] = round(m_max, 2)
        stats["percentage"] = compute_score_percentage(stats["marks_obtained"], m_max)

    summary_result = {
        "student_id": str(student_id).strip() if student_id else "All Students",
        "subject_code": str(subject_code).strip().upper() if subject_code else "All Subjects",
        "total_marks_obtained": round(total_obtained, 1),
        "total_max_marks": round(total_max, 1),
        "average_percentage": avg_pct,
        "assessment_breakdown": assessment_breakdown,
        "topic_breakdown": topic_breakdown
    }

    if as_dataframe:
        try:
            import pandas as pd
            # Format rows per assessment type for flat DataFrame representation
            df_rows = []
            for atype, stats in assessment_breakdown.items():
                df_rows.append({
                    "student_id": summary_result["student_id"],
                    "subject_code": summary_result["subject_code"],
                    "category": "Assessment",
                    "item": atype,
                    "marks_obtained": stats["marks_obtained"],
                    "max_marks": stats["max_marks"],
                    "percentage": stats["percentage"]
                })
            for top, stats in topic_breakdown.items():
                df_rows.append({
                    "student_id": summary_result["student_id"],
                    "subject_code": summary_result["subject_code"],
                    "category": "Topic",
                    "item": top,
                    "marks_obtained": stats["marks_obtained"],
                    "max_marks": stats["max_marks"],
                    "percentage": stats["percentage"]
                })
            return pd.DataFrame(df_rows)
        except ImportError:
            return summary_result

    return summary_result


SUBJECT_CODE_MAP = {
    "Data Structures": "CS201",
    "Algorithms": "CS301",
    "Calculus": "MATH101",
    "Database Systems": "CS302",
    "Operating Systems": "CS303",
    "Linear Algebra": "MATH201"
}


def seed_academic_data_from_csv(
    csv_path: Union[str, Path] = "dataset/students.csv",
    db_path: Optional[Union[str, Path]] = None
) -> Dict[str, int]:
    """
    Populate curriculum subjects, sample assessment telemetry, and attendance
    records from students.csv without duplicating entries on re-runs.

    Args:
        csv_path: Path to dataset CSV. Defaults to 'dataset/students.csv'.
        db_path: Optional custom path to SQLite database.

    Returns:
        Dict[str, int]: Count of seeded subjects, academic records, and attendance records.
    """
    import csv

    # Resolve CSV path
    resolved_csv = Path(csv_path)
    if not resolved_csv.is_file():
        candidate = Path(__file__).resolve().parent.parent / csv_path
        if candidate.is_file():
            resolved_csv = candidate
        else:
            raise FileNotFoundError(f"Dataset CSV not found at: {csv_path} or {candidate}")

    init_db(db_path)

    # 1. Read CSV records
    with open(resolved_csv, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        return {"subjects_seeded": 0, "academic_records_seeded": 0, "attendance_records_seeded": 0}

    # Ensure students exist in students table
    try:
        from src.student_manager import seed_students_from_csv
        seed_students_from_csv(csv_path=resolved_csv, db_path=db_path)
    except Exception:
        pass

    # 2. Extract & Seed Unique Subjects
    subjects_to_seed = {}
    for r in rows:
        s_name = (r.get("subject") or "").strip()
        dept = (r.get("department") or "Computer Science").strip()
        try:
            sem = int(r.get("semester", 3))
        except (ValueError, TypeError):
            sem = 3

        if s_name and s_name not in subjects_to_seed:
            s_code = SUBJECT_CODE_MAP.get(s_name, f"SUBJ-{s_name[:4].upper()}")
            subjects_to_seed[s_name] = {
                "subject_code": s_code,
                "subject_name": s_name,
                "department": dept,
                "semester": sem,
                "max_marks": 100.0,
                "credits": 4
            }

    subj_insert_sql = """
    INSERT INTO subjects (subject_code, subject_name, department, semester, max_marks, credits)
    VALUES (:subject_code, :subject_name, :department, :semester, :max_marks, :credits)
    ON CONFLICT(subject_code) DO NOTHING;
    """

    subjects_added = 0
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        for subj_payload in subjects_to_seed.values():
            cursor.execute(subj_insert_sql, subj_payload)
            if cursor.rowcount > 0:
                subjects_added += 1

    # 3. Seed Assessment & Attendance Records per Student
    academic_added = 0
    attendance_added = 0

    academic_insert_sql = """
    INSERT INTO academic_records (
        student_id, subject_code, topic, assessment_type, marks_obtained, max_marks, recorded_date
    ) VALUES (?, ?, ?, ?, ?, ?, ?);
    """

    attendance_insert_sql = """
    INSERT INTO attendance_records (student_id, subject_code, session_date, status)
    VALUES (?, ?, ?, ?);
    """

    with get_connection(db_path) as conn:
        cursor = conn.cursor()

        for r in rows:
            sid = (r.get("student_id") or "").strip()
            s_name = (r.get("subject") or "").strip()
            s_code = SUBJECT_CODE_MAP.get(s_name, f"SUBJ-{s_name[:4].upper()}")
            weak_top = (r.get("weak_topic") or "").strip() or "General Concepts"

            if not sid or not s_code:
                continue

            # Check if student already has academic records in this subject
            cursor.execute(
                "SELECT COUNT(*) AS cnt FROM academic_records WHERE student_id = ? AND subject_code = ?;",
                (sid, s_code)
            )
            has_academic = cursor.fetchone()["cnt"] > 0

            if not has_academic:
                # Add sample assessments from CSV metrics
                records_batch = []
                # Quiz
                if r.get("quiz_avg") and r["quiz_avg"].strip() != "":
                    q_val = float(r["quiz_avg"])
                    records_batch.append((sid, s_code, weak_top, "Quiz", q_val, 100.0, "2026-10-10"))

                # Assignment
                if r.get("assignment_avg") and r["assignment_avg"].strip() != "":
                    a_val = float(r["assignment_avg"])
                    records_batch.append((sid, s_code, weak_top, "Assignment", a_val, 100.0, "2026-10-20"))

                # Midterm / Historical Score
                if r.get("historical_score") and r["historical_score"].strip() != "":
                    h_val = float(r["historical_score"])
                    records_batch.append((sid, s_code, "Midterm Curriculum", "Midterm", h_val, 100.0, "2026-11-05"))

                if records_batch:
                    cursor.executemany(academic_insert_sql, records_batch)
                    academic_added += len(records_batch)

            # Check if student already has attendance records in this subject
            cursor.execute(
                "SELECT COUNT(*) AS cnt FROM attendance_records WHERE student_id = ? AND subject_code = ?;",
                (sid, s_code)
            )
            has_attendance = cursor.fetchone()["cnt"] > 0

            if not has_attendance:
                # Generate 10 standard sessions matching student's attendance_pct
                try:
                    att_pct = float(r.get("attendance_pct", 75.0))
                except (ValueError, TypeError):
                    att_pct = 75.0

                attended_count = min(10, max(0, int(round((att_pct / 100.0) * 10))))
                att_batch = []
                for idx in range(1, 11):
                    s_date = f"2026-10-{idx:02d}"
                    if idx <= attended_count:
                        status = "Late" if idx == attended_count and attended_count > 2 else "Present"
                    else:
                        status = "Absent"
                    att_batch.append((sid, s_code, s_date, status))

                cursor.executemany(attendance_insert_sql, att_batch)
                attendance_added += len(att_batch)

    return {
        "subjects_seeded": subjects_added,
        "academic_records_seeded": academic_added,
        "attendance_records_seeded": attendance_added
    }


def upsert_faculty_exam_marks(
    student_id: str,
    subject_code: str,
    assessment_type: str,
    marks_obtained: float,
    max_marks: float = 100.0,
    topic: Optional[str] = None,
    recorded_date: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
    actor_username: Optional[str] = None,
    actor_role: Optional[str] = None,
) -> int:
    """
    Insert or update a student's Mid-Sem, End-Sem, or CCA (or other valid assessment_type)
    score for a specific subject, enforcing 0 <= marks_obtained <= max_marks.
    """
    sid = str(student_id or "").strip()
    code = str(subject_code or "").strip().upper()
    atype = str(assessment_type or "").strip()

    if not sid:
        raise ValidationError("Field 'student_id' cannot be blank.")
    if not code:
        raise ValidationError("Field 'subject_code' cannot be blank.")
    if atype not in ALLOWED_ASSESSMENT_TYPES:
        raise ValidationError(
            f"Invalid assessment_type '{atype}'. Allowed: {sorted(ALLOWED_ASSESSMENT_TYPES)}"
        )
    max_m = float(max_marks)
    obtained = float(marks_obtained)
    if max_m <= 0:
        raise ValidationError(f"Field 'max_marks' must be > 0. Got: {max_marks}")
    if not (0.0 <= obtained <= max_m):
        raise ValidationError(
            f"Score out of range: marks_obtained ({obtained}) must be between 0.0 and max_marks ({max_m})."
        )

    init_db(db_path)
    topic_clean = str(topic).strip() if topic and str(topic).strip() else atype
    date_clean = str(recorded_date).strip() if recorded_date else None

    with get_connection(db_path) as conn:
        _verify_student_exists(conn, sid)
        _verify_subject_exists(conn, code)
        existing = conn.execute(
            """
            SELECT id FROM academic_records
            WHERE student_id = ? AND subject_code = ? AND assessment_type = ?
            ORDER BY id DESC LIMIT 1;
            """,
            (sid, code, atype),
        ).fetchone()

        if existing:
            conn.execute(
                """
                UPDATE academic_records
                SET marks_obtained = ?, max_marks = ?, topic = ?,
                    recorded_date = COALESCE(?, recorded_date)
                WHERE id = ?;
                """,
                (obtained, max_m, topic_clean, date_clean, existing["id"]),
            )
            return int(existing["id"])

        cursor = conn.execute(
            """
            INSERT INTO academic_records (
                student_id, subject_code, topic, assessment_type, marks_obtained, max_marks, recorded_date
            ) VALUES (?, ?, ?, ?, ?, ?, COALESCE(?, CURRENT_DATE));
            """,
            (sid, code, topic_clean, atype, obtained, max_m, date_clean),
        )
        row_id = int(cursor.lastrowid)
        conn.execute(
            """
            INSERT INTO audit_logs (actor_username, actor_role, action, target, details)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(actor_username or "system"),
                str(actor_role or "Faculty"),
                "Update Exam Marks",
                sid,
                f"{code} | {atype}: {obtained}/{max_m}",
            ),
        )
        return row_id


def get_faculty_records(
    section: Optional[str] = None,
    subject_code: Optional[str] = None,
    student_id: Optional[str] = None,
    cluster_id: Optional[str] = None,
    search_query: Optional[str] = None,
    limit: int = 100,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Retrieve saved attendance and exam mark records (Mid-Sem, End-Sem, CCA, etc.)
    with student names, sections, clusters, and composite average percentages.
    """
    init_db(db_path)
    safe_limit = max(10, min(int(limit or 100), 500))
    conditions_stu: List[str] = []
    params_stu: List[Any] = []

    if cluster_id and str(cluster_id).strip() and str(cluster_id).strip() != "All":
        conditions_stu.append("COALESCE(s.cluster_id, 'Cluster-1') = ?")
        params_stu.append(str(cluster_id).strip())
    if section and str(section).strip() and str(section).strip() != "All":
        conditions_stu.append("COALESCE(s.section, 'Sec-A') = ?")
        params_stu.append(str(section).strip())
    if student_id and str(student_id).strip():
        conditions_stu.append("s.student_id = ?")
        params_stu.append(str(student_id).strip())
    if search_query and str(search_query).strip():
        like = f"%{str(search_query).strip()}%"
        conditions_stu.append("(s.student_id LIKE ? OR s.full_name LIKE ?)")
        params_stu.extend([like, like])

    att_conds = list(conditions_stu)
    att_params = list(params_stu)
    if subject_code and str(subject_code).strip() and str(subject_code).strip() != "All":
        att_conds.append("a.subject_code = ?")
        att_params.append(str(subject_code).strip().upper())
    att_where = f"WHERE {' AND '.join(att_conds)}" if att_conds else ""

    mark_conds = list(conditions_stu)
    mark_params = list(params_stu)
    if subject_code and str(subject_code).strip() and str(subject_code).strip() != "All":
        mark_conds.append("ar.subject_code = ?")
        mark_params.append(str(subject_code).strip().upper())
    mark_where = f"WHERE {' AND '.join(mark_conds)}" if mark_conds else ""

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            f"""
            SELECT a.id, a.student_id, s.full_name, COALESCE(s.cluster_id, 'Cluster-1') AS cluster_id,
                   COALESCE(a.section, s.section, 'Sec-A') AS section,
                   a.subject_code, a.session_date, a.status
            FROM attendance_records a
            JOIN students s ON a.student_id = s.student_id
            {att_where}
            ORDER BY a.session_date DESC, a.id DESC
            LIMIT ?;
            """,
            att_params + [safe_limit],
        )
        att_rows = rows_to_dicts(cursor)

        cursor.execute(
            f"""
            SELECT ar.id, ar.student_id, s.full_name, COALESCE(s.cluster_id, 'Cluster-1') AS cluster_id,
                   COALESCE(s.section, 'Sec-A') AS section,
                   ar.subject_code, ar.assessment_type, ar.marks_obtained, ar.max_marks, ar.recorded_date
            FROM academic_records ar
            JOIN students s ON ar.student_id = s.student_id
            {mark_where}
            ORDER BY ar.recorded_date DESC, ar.id DESC
            LIMIT ?;
            """,
            mark_params + [safe_limit],
        )
        mark_rows = rows_to_dicts(cursor)

    for m in mark_rows:
        m["percentage"] = compute_score_percentage(m["marks_obtained"], m["max_marks"])

    return {"attendance_records": att_rows, "marks_records": mark_rows}


if __name__ == "__main__":
    stats = seed_academic_data_from_csv()
    print("=" * 50)
    print("Edu Track AI - Academic Data Seeder")
    print("=" * 50)
    print(f" - Subjects Added:           {stats['subjects_seeded']}")
    print(f" - Academic Records Added:   {stats['academic_records_seeded']}")
    print(f" - Attendance Records Added: {stats['attendance_records_seeded']}")
    print("=" * 50)
    print("Seeding completed successfully.")

