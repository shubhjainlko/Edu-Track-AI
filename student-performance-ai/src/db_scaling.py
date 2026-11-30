"""
src/db_scaling.py - Database Indexing, Partitioning, Sharding, Replication & Denormalization.

Provides PostgreSQL + SQLite compatible scaling utilities:
1. Idempotent B-tree index creation on high-frequency lookup/join/filter/sort columns.
2. PostgreSQL declarative table-partitioning DDL generator (`build_partition_ddl`).
3. Logical shard key resolution & shard/read-replica engine routing.
4. Denormalized `student_performance_summary` pre-aggregation table & refresh helper.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

try:
    from src.db import (
        DEFAULT_DB_PATH,
        get_connection,
        get_database_backend,
        get_pool_config,
        get_sqlalchemy_engine,
        init_db,
        rows_to_dicts,
    )
except ImportError:
    from db import (
        DEFAULT_DB_PATH,
        get_connection,
        get_database_backend,
        get_pool_config,
        get_sqlalchemy_engine,
        init_db,
        rows_to_dicts,
    )


def _normalize_pg_url(url: str) -> str:
    clean = str(url or "").strip()
    if clean.startswith("postgres://"):
        return "postgresql://" + clean[len("postgres://"):]
    return clean

SCALING_INDEX_STATEMENTS: List[tuple[str, str]] = [
    ("idx_students_student_id", "CREATE INDEX IF NOT EXISTS idx_students_student_id ON students(student_id);"),
    ("idx_students_section", "CREATE INDEX IF NOT EXISTS idx_students_section ON students(section);"),
    ("idx_students_department", "CREATE INDEX IF NOT EXISTS idx_students_department ON students(department);"),
    ("idx_academic_student_id", "CREATE INDEX IF NOT EXISTS idx_academic_student_id ON academic_records(student_id);"),
    ("idx_academic_subject_code", "CREATE INDEX IF NOT EXISTS idx_academic_subject_code ON academic_records(subject_code);"),
    ("idx_attendance_student_id", "CREATE INDEX IF NOT EXISTS idx_attendance_student_id ON attendance_records(student_id);"),
    ("idx_attendance_session_date", "CREATE INDEX IF NOT EXISTS idx_attendance_session_date ON attendance_records(session_date);"),
    ("idx_audit_logs_created_at", "CREATE INDEX IF NOT EXISTS idx_audit_logs_created_at ON audit_logs(created_at);"),
]

_SHARD_MAP: Dict[str, str] = {
    "cluster-1": "shard_1",
    "cluster-2": "shard_2",
    "cluster-3": "shard_3",
    "cluster-4": "shard_4",
    "cluster-5": "shard_5",
    "sec-a": "shard_1",
    "sec-b": "shard_2",
    "sec-c": "shard_3",
}


def ensure_scaling_indexes(db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Create all high-frequency lookup/join/filter/sort indexes idempotently."""
    init_db(db_path)
    ensured: List[str] = []
    with get_connection(db_path) as conn:
        for idx_name, ddl in SCALING_INDEX_STATEMENTS:
            conn.execute(ddl)
            ensured.append(idx_name)
    return {
        "ok": True,
        "backend": get_database_backend(custom_path=db_path),
        "indexes_ensured": ensured,
    }


def build_partition_ddl(
    table_name: str,
    strategy: str = "range",
    partition_keys: Optional[Sequence[str]] = None,
) -> List[str]:
    """
    Generate PostgreSQL declarative partitioning DDL for high-growth tables
    (`attendance_records`, `academic_records`, `audit_logs`).
    """
    tbl = str(table_name or "").strip().lower()
    strat = str(strategy or "range").strip().lower()
    ddls: List[str] = []

    if tbl == "attendance_records":
        ddls.append(
            "CREATE TABLE IF NOT EXISTS attendance_records_part ("
            "id BIGINT, student_id TEXT NOT NULL, subject_code TEXT NOT NULL, "
            "session_date TEXT NOT NULL, status TEXT NOT NULL, section TEXT, "
            "PRIMARY KEY (id, session_date)) PARTITION BY RANGE (session_date);"
        )
        years = list(partition_keys) if partition_keys else ["2025", "2026", "2027"]
        for yr in years:
            y_int = int(yr)
            ddls.append(
                f"CREATE TABLE IF NOT EXISTS attendance_records_{y_int} "
                f"PARTITION OF attendance_records_part "
                f"FOR VALUES FROM ('{y_int}-01-01') TO ('{y_int + 1}-01-01');"
            )
    elif tbl == "academic_records":
        if strat == "list":
            ddls.append(
                "CREATE TABLE IF NOT EXISTS academic_records_part ("
                "id BIGINT, student_id TEXT NOT NULL, subject_code TEXT NOT NULL, "
                "assessment_type TEXT NOT NULL, marks_obtained DOUBLE PRECISION NOT NULL, "
                "max_marks DOUBLE PRECISION NOT NULL, recorded_date TEXT, "
                "PRIMARY KEY (id, subject_code)) PARTITION BY LIST (subject_code);"
            )
            subjects = list(partition_keys) if partition_keys else ["CS401", "CS402", "CS403", "CS404", "MATH401"]
            for subj in subjects:
                safe_s = "".join(ch for ch in str(subj).upper() if ch.isalnum())
                ddls.append(
                    f"CREATE TABLE IF NOT EXISTS academic_records_{safe_s.lower()} "
                    f"PARTITION OF academic_records_part FOR VALUES IN ('{safe_s}');"
                )
        else:
            ddls.append(
                "CREATE TABLE IF NOT EXISTS academic_records_part ("
                "id BIGINT, student_id TEXT NOT NULL, subject_code TEXT NOT NULL, "
                "assessment_type TEXT NOT NULL, marks_obtained DOUBLE PRECISION NOT NULL, "
                "max_marks DOUBLE PRECISION NOT NULL, recorded_date TEXT NOT NULL, "
                "PRIMARY KEY (id, recorded_date)) PARTITION BY RANGE (recorded_date);"
            )
            years = list(partition_keys) if partition_keys else ["2025", "2026", "2027"]
            for yr in years:
                y_int = int(yr)
                ddls.append(
                    f"CREATE TABLE IF NOT EXISTS academic_records_{y_int} "
                    f"PARTITION OF academic_records_part "
                    f"FOR VALUES FROM ('{y_int}-01-01') TO ('{y_int + 1}-01-01');"
                )
    elif tbl == "audit_logs":
        ddls.append(
            "CREATE TABLE IF NOT EXISTS audit_logs_part ("
            "id BIGINT, actor_username TEXT NOT NULL, actor_role TEXT NOT NULL, "
            "action TEXT NOT NULL, target TEXT, details TEXT, created_at TEXT NOT NULL, "
            "PRIMARY KEY (id, created_at)) PARTITION BY RANGE (created_at);"
        )
        years = list(partition_keys) if partition_keys else ["2025", "2026", "2027"]
        for yr in years:
            y_int = int(yr)
            ddls.append(
                f"CREATE TABLE IF NOT EXISTS audit_logs_{y_int} "
                f"PARTITION OF audit_logs_part "
                f"FOR VALUES FROM ('{y_int}-01-01') TO ('{y_int + 1}-01-01');"
            )
    else:
        raise ValueError(f"Unsupported partition target table: '{table_name}'.")

    return ddls


def resolve_shard_key(cohort_or_section: str, num_shards: int = 5) -> str:
    """Resolve a cohort (`Cluster-1`..`Cluster-5`), section (`Sec-A`..), or ID to a shard key."""
    clean = str(cohort_or_section or "").strip().lower()
    if clean in _SHARD_MAP:
        return _SHARD_MAP[clean]
    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()
    idx = (int(digest[:8], 16) % max(1, int(num_shards))) + 1
    return f"shard_{idx}"


def get_shard_engine(
    shard_key: str,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Any:
    """
    Return the SQLAlchemy Engine for `shard_key` (`SHARD_1_DATABASE_URL` .. `SHARD_N_DATABASE_URL`),
    falling back cleanly to the primary/SQLite engine when dedicated shard URLs are unset.
    """
    env_name = f"{str(shard_key).strip().upper()}_DATABASE_URL"
    shard_url = os.getenv(env_name, "").strip()
    if shard_url:
        from sqlalchemy import create_engine

        pool_cfg = get_pool_config()
        return create_engine(
            _normalize_pg_url(shard_url),
            future=True,
            pool_pre_ping=pool_cfg["pool_pre_ping"],
            pool_size=pool_cfg["pool_size"],
            max_overflow=pool_cfg["max_overflow"],
        )
    return get_sqlalchemy_engine(custom_path=db_path)


def get_replica_or_primary_target() -> Dict[str, Any]:
    """Return read-replica vs. primary routing metadata without exposing credentials."""
    read_url = os.getenv("READ_DATABASE_URL", "").strip()
    primary_url = os.getenv("DATABASE_URL", "").strip()
    if read_url:
        return {"backend": "postgresql", "target": "read_replica", "replica_configured": True}
    if primary_url:
        return {"backend": "postgresql", "target": "primary_postgres", "replica_configured": False}
    return {"backend": "sqlite", "target": "local_sqlite", "replica_configured": False}


def ensure_summary_table(conn: Any) -> None:
    """Create the denormalized `student_performance_summary` table idempotently."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS student_performance_summary (
            student_id TEXT PRIMARY KEY,
            full_name TEXT NOT NULL,
            department TEXT,
            semester INTEGER,
            section TEXT,
            attendance_pct REAL NOT NULL DEFAULT 0.0,
            assessment_avg REAL NOT NULL DEFAULT 0.0,
            records_count INTEGER NOT NULL DEFAULT 0,
            risk_indicator TEXT NOT NULL DEFAULT 'Low Risk',
            cluster_label TEXT NOT NULL DEFAULT 'Consistent Learner',
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def refresh_student_performance_summary(
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Refresh the denormalized `student_performance_summary` table by pre-aggregating
    attendance %, assessment averages, and risk/cluster indicators across students.
    """
    init_db(db_path)
    with get_connection(db_path) as conn:
        ensure_summary_table(conn)
        cur = conn.cursor()
        cur.execute("SELECT student_id, full_name, department, semester, section FROM students ORDER BY student_id ASC")
        students = rows_to_dicts(cur)

        cur.execute(
            """
            SELECT student_id,
                   AVG(CASE WHEN max_marks > 0 THEN (marks_obtained * 100.0 / max_marks) ELSE 0.0 END) AS avg_pct,
                   COUNT(*) AS cnt
            FROM academic_records
            GROUP BY student_id
            """
        )
        acad_map = {r["student_id"]: r for r in rows_to_dicts(cur)}

        cur.execute(
            """
            SELECT student_id,
                   AVG(CASE WHEN status = 'Present' THEN 100.0 WHEN status = 'Late' THEN 50.0 ELSE 0.0 END) AS att_pct
            FROM attendance_records
            GROUP BY student_id
            """
        )
        att_map = {r["student_id"]: float(r["att_pct"] or 0.0) for r in rows_to_dicts(cur)}

        conn.execute("DELETE FROM student_performance_summary")
        inserted = 0
        for s in students:
            sid = str(s["student_id"])
            acad = acad_map.get(sid, {})
            avg_pct = round(float(acad.get("avg_pct") or 0.0), 2)
            rec_cnt = int(acad.get("cnt") or 0)
            att_pct = round(float(att_map.get(sid, 0.0)), 2)

            if (att_pct > 0 and att_pct < 65.0) or (rec_cnt > 0 and avg_pct < 45.0):
                risk = "High Risk"
                cluster = "At-Risk Needs Support"
            elif (att_pct > 0 and att_pct < 75.0) or (rec_cnt > 0 and avg_pct < 65.0):
                risk = "Medium Risk"
                cluster = "Developing Consistency"
            else:
                risk = "Low Risk"
                cluster = "Consistent High Performer" if avg_pct >= 80.0 else "Steady Learner"

            conn.execute(
                """
                INSERT INTO student_performance_summary
                    (student_id, full_name, department, semester, section,
                     attendance_pct, assessment_avg, records_count, risk_indicator, cluster_label)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    str(s.get("full_name") or sid),
                    s.get("department"),
                    s.get("semester"),
                    s.get("section"),
                    att_pct,
                    avg_pct,
                    rec_cnt,
                    risk,
                    cluster,
                ),
            )
            inserted += 1

    return {"ok": True, "rows_refreshed": inserted}
