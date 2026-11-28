"""
db.py - SQLite Database Management Module for Edu Track AI.

Manages relational persistence for student profiles, enrollment status,
and academic metadata with configurable database paths, context-managed connections,
and schema initialization.
"""

import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlparse

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "dataset" / "edutrack.db"
_ENGINE_CACHE: Dict[str, Any] = {}


def _is_default_target(custom_path: Optional[Union[str, Path]]) -> bool:
    """Return True when caller did not specify an explicit non-default SQLite path."""
    if custom_path is None:
        return True
    try:
        return Path(custom_path).resolve() == DEFAULT_DB_PATH.resolve()
    except Exception:
        return False


def _load_dotenv_if_available() -> None:
    """Load local .env file if python-dotenv is installed (skipped during pytest isolation)."""
    if os.getenv("PYTEST_CURRENT_TEST"):
        return
    try:
        from dotenv import load_dotenv

        pkg_env = Path(__file__).resolve().parent.parent / ".env"
        root_env = Path(__file__).resolve().parent.parent.parent / ".env"
        if pkg_env.exists():
            load_dotenv(dotenv_path=pkg_env, override=False)
        elif root_env.exists():
            load_dotenv(dotenv_path=root_env, override=False)
        else:
            load_dotenv(override=False)
    except ImportError:
        pass


def resolve_database_config(custom_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Resolve database backend configuration from `DATABASE_URL` (env / `.env` / `st.secrets`)
    for cloud PostgreSQL deployments, falling back cleanly to local SQLite (`dataset/edutrack.db`).
    Credentials are always masked in `masked_url`.
    """
    _load_dotenv_if_available()
    raw_url = os.getenv("DATABASE_URL", "").strip()
    if not raw_url:
        try:
            import streamlit as st
            sec_url = st.secrets.get("DATABASE_URL", "")
            if isinstance(sec_url, str) and sec_url.strip():
                raw_url = sec_url.strip()
        except Exception:
            pass

    if raw_url and _is_default_target(custom_path):
        parsed = urlparse(raw_url)
        scheme = (parsed.scheme or "").lower()
        if scheme.startswith("postgres"):
            sa_url = raw_url
            if sa_url.startswith("postgres://"):
                sa_url = "postgresql+psycopg2://" + sa_url[len("postgres://"):]
            elif sa_url.startswith("postgresql://"):
                sa_url = "postgresql+psycopg2://" + sa_url[len("postgresql://"):]
            host = parsed.hostname or "localhost"
            port = f":{parsed.port}" if parsed.port else ""
            dbname = parsed.path or "/edutrack"
            return {
                "backend": "postgresql",
                "is_external": True,
                "url": raw_url,
                "sqlalchemy_url": sa_url,
                "masked_url": f"postgresql://***@{host}{port}{dbname}",
                "sqlite_path": get_db_path(custom_path),
            }

    db_file = get_db_path(custom_path)
    sqlite_url = f"sqlite:///{db_file.as_posix()}"
    return {
        "backend": "sqlite",
        "is_external": False,
        "url": sqlite_url,
        "sqlalchemy_url": sqlite_url,
        "masked_url": sqlite_url,
        "sqlite_path": db_file,
    }


def get_sqlalchemy_engine(custom_path: Optional[Union[str, Path]] = None) -> Any:
    """Return a cached SQLAlchemy Engine for PostgreSQL (`DATABASE_URL`) or SQLite fallback."""
    from sqlalchemy import create_engine

    cfg = resolve_database_config(custom_path=custom_path)
    sa_url = cfg["sqlalchemy_url"]
    cached = _ENGINE_CACHE.get(sa_url)
    if cached is not None:
        return cached
    kwargs: Dict[str, Any] = {"future": True, "pool_pre_ping": True}
    if cfg["backend"] == "sqlite":
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(sa_url, **kwargs)
    _ENGINE_CACHE[sa_url] = engine
    return engine


def get_database_backend(custom_path: Optional[Union[str, Path]] = None) -> str:
    """Return active database backend name: `'postgresql'` or `'sqlite'`."""
    return str(resolve_database_config(custom_path=custom_path)["backend"])


class _CompatRow:
    """Row wrapper supporting both mapping (`row['col']`) and sequence (`row[0]`) access."""

    def __init__(self, keys: Sequence[str], values: Sequence[Any]) -> None:
        self._keys = list(keys)
        self._values = list(values)
        self._map = dict(zip(self._keys, self._values))

    def __getitem__(self, item: Union[str, int]) -> Any:
        if isinstance(item, int):
            return self._values[item]
        return self._map[item]

    def keys(self) -> List[str]:
        return list(self._keys)

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._values)


class _CompatResult:
    """Cursor-like wrapper around SQLAlchemy Result."""

    def __init__(self, rows: List[_CompatRow], rowcount: int = 0, lastrowid: int = 0) -> None:
        self._rows = rows
        self.rowcount = rowcount
        self.lastrowid = lastrowid

    def fetchone(self) -> Optional[_CompatRow]:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> List[_CompatRow]:
        return list(self._rows)


def _translate_sql_for_sa(sql: str, params: Any, dialect: str = "postgresql") -> Tuple[str, Dict[str, Any]]:
    """Convert `?` positional placeholders and SQLite `INSERT OR IGNORE` for SQLAlchemy execution."""
    out_sql = sql.strip()
    if dialect == "postgresql" and re.match(r"^INSERT\s+OR\s+IGNORE\s+INTO\s+", out_sql, flags=re.IGNORECASE):
        out_sql = re.sub(r"^INSERT\s+OR\s+IGNORE\s+INTO\s+", "INSERT INTO ", out_sql, flags=re.IGNORECASE)
        out_sql = out_sql.rstrip(";") + " ON CONFLICT DO NOTHING"

    if isinstance(params, dict):
        return out_sql, dict(params)

    if params is None:
        return out_sql, {}

    seq = list(params)
    bound: Dict[str, Any] = {}
    parts: List[str] = []
    p_idx = 0
    for ch in out_sql:
        if ch == "?" and p_idx < len(seq):
            pname = f"p_{p_idx}"
            parts.append(f":{pname}")
            bound[pname] = seq[p_idx]
            p_idx += 1
        else:
            parts.append(ch)
    return "".join(parts), bound


class _SQLAlchemyCompatConnection:
    """Lightweight DB-API-like wrapper over a SQLAlchemy Connection for dual-dialect SQL."""

    def __init__(self, sa_conn: Any, dialect: str = "postgresql") -> None:
        self._conn = sa_conn
        self._dialect = dialect

    def execute(self, sql: str, params: Any = None) -> _CompatResult:
        from sqlalchemy import text

        t_sql, bound = _translate_sql_for_sa(sql, params, dialect=self._dialect)
        res = self._conn.execute(text(t_sql), bound)
        rows: List[_CompatRow] = []
        if res.returns_rows:
            cols = list(res.keys())
            rows = [_CompatRow(cols, tuple(r)) for r in res.fetchall()]
        last_id = 0
        try:
            if res.inserted_primary_key:
                last_id = int(res.inserted_primary_key[0] or 0)
        except Exception:
            last_id = 0
        return _CompatResult(rows=rows, rowcount=int(res.rowcount or 0), lastrowid=last_id)

    def executemany(self, sql: str, seq_of_params: Sequence[Any]) -> _CompatResult:
        total = 0
        for p in seq_of_params:
            r = self.execute(sql, p)
            total += max(0, r.rowcount)
        return _CompatResult(rows=[], rowcount=total, lastrowid=0)

    def cursor(self) -> "_SQLAlchemyCompatConnection":
        return self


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
def get_connection(db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH) -> Iterator[Any]:
    """
    Context manager providing a transactional database connection:
    - Uses SQLAlchemy + PostgreSQL when `DATABASE_URL` is configured (and no custom SQLite path is given).
    - Falls back to local SQLite (`PRAGMA foreign_keys = ON`) for local development and tests.
    """
    cfg = resolve_database_config(custom_path=db_path)
    if cfg["backend"] == "postgresql":
        engine = get_sqlalchemy_engine(custom_path=db_path)
        with engine.begin() as sa_conn:
            yield _SQLAlchemyCompatConnection(sa_conn, dialect="postgresql")
        return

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


def init_db(db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH) -> None:
    """
    Initialize database schema and indices across both SQLite and PostgreSQL.
    Idempotent and safe to run multiple times.
    """
    cfg = resolve_database_config(custom_path=db_path)
    is_pg = cfg["backend"] == "postgresql"
    pk_def = "SERIAL PRIMARY KEY" if is_pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
    real_type = "DOUBLE PRECISION" if is_pg else "REAL"

    with get_connection(db_path) as conn:
        if not is_pg:
            conn.execute("PRAGMA foreign_keys = ON;")

        # 1. Students table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS students (
                id {pk_def},
                student_id TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                email TEXT,
                department TEXT NOT NULL,
                semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 12),
                enrollment_year INTEGER,
                section TEXT DEFAULT 'Sec-A',
                cluster_id TEXT DEFAULT 'Cluster-1',
                cluster_label TEXT DEFAULT 'Steady Core Learners',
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
            f"""
            CREATE TABLE IF NOT EXISTS subjects (
                id {pk_def},
                subject_code TEXT NOT NULL UNIQUE,
                subject_name TEXT NOT NULL,
                department TEXT NOT NULL,
                semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 12),
                max_marks {real_type} NOT NULL DEFAULT 100,
                credits INTEGER NOT NULL DEFAULT 4,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_subjects_code ON subjects(subject_code);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_subjects_dept_sem ON subjects(department, semester);")

        # 3. Academic records table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS academic_records (
                id {pk_def},
                student_id TEXT NOT NULL,
                subject_code TEXT NOT NULL,
                topic TEXT,
                assessment_type TEXT NOT NULL,
                marks_obtained {real_type} NOT NULL,
                max_marks {real_type} NOT NULL DEFAULT 100,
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
            f"""
            CREATE TABLE IF NOT EXISTS attendance_records (
                id {pk_def},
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

        # 5. Users table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS users (
                id {pk_def},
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

        # 6. Interventions table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS interventions (
                id {pk_def},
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

        # 7. Study check-ins table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS study_checkins (
                id {pk_def},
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

        # 8. Audit logs table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id {pk_def},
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

        # Safe idempotent column migrations for existing databases
        if is_pg:
            stu_cols = {
                r["column_name"]
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns WHERE table_name = 'students'"
                ).fetchall()
            }
            att_cols = {
                r["column_name"]
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns WHERE table_name = 'attendance_records'"
                ).fetchall()
            }
        else:
            stu_cols = {r["name"] for r in conn.execute("PRAGMA table_info(students);").fetchall()}
            att_cols = {r["name"] for r in conn.execute("PRAGMA table_info(attendance_records);").fetchall()}

        if "section" not in stu_cols:
            conn.execute("ALTER TABLE students ADD COLUMN section TEXT DEFAULT 'Sec-A';")
        if "cluster_id" not in stu_cols:
            conn.execute("ALTER TABLE students ADD COLUMN cluster_id TEXT DEFAULT 'Cluster-1';")
        if "cluster_label" not in stu_cols:
            conn.execute("ALTER TABLE students ADD COLUMN cluster_label TEXT DEFAULT 'Steady Core Learners';")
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
