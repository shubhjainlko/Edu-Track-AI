"""
db.py - SQLite Database Management Module for Edu Track AI.

Manages relational persistence for student profiles, enrollment status,
and academic metadata with configurable database paths, context-managed connections,
and schema initialization.
"""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional, Union, Dict, Any, List

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "dataset" / "edutrack.db"


def get_db_path(custom_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve database path from argument, env variable, or default dataset/edutrack.db."""
    if custom_path is not None:
        target = Path(custom_path)
    elif os.getenv("EDUTRACK_DB_PATH"):
        target = Path(os.getenv("EDUTRACK_DB_PATH"))
    else:
        target = DEFAULT_DB_PATH

    if not target.is_absolute():
        if not target.exists():
            candidate = Path(__file__).resolve().parent.parent / target
            if candidate.exists() or candidate.parent.exists():
                target = candidate

    target.parent.mkdir(parents=True, exist_ok=True)
    return target


@contextmanager
def get_connection(db_path: Union[str, Path] = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """
    Context manager providing a transactional SQLite connection with dictionary row access.
    Enforces foreign key constraints (PRAGMA foreign_keys = ON) and handles commit/rollback.
    """
    resolved_path = get_db_path(db_path)
    conn = sqlite3.connect(resolved_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# Alias for backward compatibility
get_db_connection = get_connection


def init_db(db_path: Union[str, Path] = DEFAULT_DB_PATH) -> None:
    """
    Initialize SQLite database schema and indices.
    Idempotent and safe to run multiple times.

    Tables initialized:
    - students: Core student demographics & enrollment status
    - subjects: Academic curriculum catalog with credits and max marks
    - academic_records: Telemetry per assessment/topic with FK to students & subjects
    - attendance_records: Session-level attendance logs with FK to students & subjects
    """
    with get_connection(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")

        # 1. Students table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                email TEXT,
                department TEXT NOT NULL,
                semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 12),
                enrollment_year INTEGER,
                section TEXT DEFAULT 'Sec-A',
                status TEXT NOT NULL DEFAULT 'Active',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_students_student_id ON students(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_students_department ON students(department);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_students_status ON students(status);")

        # 2. Subjects table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS subjects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject_code TEXT NOT NULL UNIQUE,
                subject_name TEXT NOT NULL,
                department TEXT NOT NULL,
                semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 12),
                max_marks REAL NOT NULL DEFAULT 100,
                credits INTEGER NOT NULL DEFAULT 4,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_subjects_code ON subjects(subject_code);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_subjects_dept_sem ON subjects(department, semester);")

        # 3. Academic records table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS academic_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                subject_code TEXT NOT NULL,
                topic TEXT,
                assessment_type TEXT NOT NULL,
                marks_obtained REAL NOT NULL,
                max_marks REAL NOT NULL DEFAULT 100,
                recorded_date TEXT NOT NULL DEFAULT CURRENT_DATE,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE ON UPDATE CASCADE,
                FOREIGN KEY (subject_code) REFERENCES subjects(subject_code) ON DELETE CASCADE ON UPDATE CASCADE
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_academic_student ON academic_records(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_academic_subject ON academic_records(subject_code);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_academic_type ON academic_records(assessment_type);")

        # 4. Attendance records table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                subject_code TEXT NOT NULL,
                section TEXT,
                session_date TEXT NOT NULL DEFAULT CURRENT_DATE,
                status TEXT NOT NULL CHECK (status IN ('Present', 'Absent', 'Late')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE ON UPDATE CASCADE,
                FOREIGN KEY (subject_code) REFERENCES subjects(subject_code) ON DELETE CASCADE ON UPDATE CASCADE
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_student ON attendance_records(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_subject ON attendance_records(subject_code);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance_records(session_date);")

        # 5. Users table for role-based authentication and student data privacy
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('Admin', 'Teacher', 'Student')),
                full_name TEXT NOT NULL,
                student_id TEXT UNIQUE,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_username ON users(username);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_role ON users(role);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_student_id ON users(student_id);")

        # 6. Interventions table - structured educator support logs per student
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS interventions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                subject_code TEXT,
                topic TEXT,
                action_taken TEXT NOT NULL,
                notes TEXT,
                status TEXT NOT NULL DEFAULT 'Open'
                    CHECK (status IN ('Open', 'In Progress', 'Resolved', 'Cancelled')),
                due_date TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_interventions_student ON interventions(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_interventions_status ON interventions(status);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_interventions_due ON interventions(due_date);")

        # 7. Study check-ins table - student daily study habit & streak tracking
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS study_checkins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                checkin_date TEXT NOT NULL DEFAULT CURRENT_DATE,
                topic TEXT NOT NULL,
                minutes_studied INTEGER NOT NULL CHECK (minutes_studied >= 0),
                completed_target INTEGER NOT NULL DEFAULT 0 CHECK (completed_target IN (0, 1)),
                notes TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_study_checkins_student ON study_checkins(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_study_checkins_date ON study_checkins(checkin_date);")

        # 8. Audit logs table - tracks key Admin & Faculty actions
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor_username TEXT NOT NULL,
                actor_role TEXT NOT NULL,
                action TEXT NOT NULL,
                target TEXT,
                details TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_logs_created ON audit_logs(created_at);")

        # Safe idempotent column migrations for existing SQLite databases
        stu_cols = {r["name"] for r in conn.execute("PRAGMA table_info(students);").fetchall()}
        if "section" not in stu_cols:
            conn.execute("ALTER TABLE students ADD COLUMN section TEXT DEFAULT 'Sec-A';")
        att_cols = {r["name"] for r in conn.execute("PRAGMA table_info(attendance_records);").fetchall()}
        if "section" not in att_cols:
            conn.execute("ALTER TABLE attendance_records ADD COLUMN section TEXT;")


def log_audit_event(
    actor_username: str,
    actor_role: str,
    action: str,
    target: Optional[str] = None,
    details: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> int:
    """Record an Admin or Faculty action in the SQLite `audit_logs` table."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO audit_logs (actor_username, actor_role, action, target, details)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(actor_username or "system").strip(),
                str(actor_role or "System").strip(),
                str(action or "action").strip(),
                str(target).strip() if target else None,
                str(details).strip() if details else None,
            ),
        )
        return int(cur.lastrowid)


def list_audit_logs(
    limit: int = 100,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Return recent audit log entries ordered newest-first."""
    init_db(db_path)
    safe_limit = max(1, min(int(limit or 100), 500))
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, actor_username, actor_role, action, target, details, created_at
            FROM audit_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def upsert_student(
    student_data: Dict[str, Any],
    db_path: Union[str, Path] = DEFAULT_DB_PATH
) -> int:
    """Insert a new student profile or update an existing record on student_id conflict."""
    sql = """
    INSERT INTO students (
        student_id, full_name, email, department, semester, enrollment_year, status
    ) VALUES (
        :student_id, :full_name, :email, :department, :semester, :enrollment_year, :status
    )
    ON CONFLICT(student_id) DO UPDATE SET
        full_name = excluded.full_name,
        email = COALESCE(excluded.email, students.email),
        department = excluded.department,
        semester = excluded.semester,
        enrollment_year = COALESCE(excluded.enrollment_year, students.enrollment_year),
        status = excluded.status,
        updated_at = CURRENT_TIMESTAMP;
    """
    payload = {
        "student_id": student_data["student_id"],
        "full_name": student_data["full_name"],
        "email": student_data.get("email"),
        "department": student_data["department"],
        "semester": int(student_data["semester"]),
        "enrollment_year": student_data.get("enrollment_year"),
        "status": student_data.get("status", "Active"),
    }

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, payload)
        return cursor.lastrowid or 0


def get_student_by_id(
    student_id: str,
    db_path: Union[str, Path] = DEFAULT_DB_PATH
) -> Optional[Dict[str, Any]]:
    """Retrieve a single student record by their unique student_id."""
    sql = "SELECT * FROM students WHERE student_id = ? LIMIT 1;"
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, (student_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def list_students(
    department: Optional[str] = None,
    status: Optional[str] = "Active",
    db_path: Union[str, Path] = DEFAULT_DB_PATH
) -> List[Dict[str, Any]]:
    """List students filtered by department and/or status."""
    conditions = []
    params = []

    if department:
        conditions.append("department = ?")
        params.append(department)

    if status:
        conditions.append("status = ?")
        params.append(status)

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"SELECT * FROM students {where_clause} ORDER BY student_id ASC;"

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, params)
        return [dict(row) for row in cursor.fetchall()]


# Re-export high-level student manager operations for direct access via src.db
from src.student_manager import (
    add_student,
    get_all_students,
    search_students,
    filter_students,
    update_student,
    delete_student,
    seed_students_from_csv,
    ValidationError,
    DuplicateStudentError,
    StudentManagerError
)

if __name__ == "__main__":
    init_db()
    print(f"Edu Track AI database initialized successfully at: {get_db_path()}")
