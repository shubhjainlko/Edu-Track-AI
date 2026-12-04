"""Tests for audit logging (marks, attendance, roles) and Alembic migrations."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest
alembic = pytest.importorskip("alembic")
pytest.importorskip("sqlalchemy")
from alembic import command
from alembic.config import Config

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.academic_manager import record_attendance, upsert_faculty_exam_marks
from src.auth import create_user, update_user_role
from src.db import get_connection, init_db, list_audit_logs


def test_audit_log_records_marks_attendance_and_role_changes(tmp_path: Path) -> None:
    """Verify audit_logs records who changed marks, attendance, or roles, and when."""
    db_file = tmp_path / "audit_events.db"
    init_db(db_file)
    with get_connection(db_file) as conn:
        conn.execute(
            "INSERT INTO subjects (subject_code, subject_name, department, semester) VALUES ('CS401', 'Algorithms', 'CSE', 4)"
        )
        conn.execute(
            "INSERT INTO students (student_id, full_name, department, semester, section) VALUES ('STU_AUD1', 'Meera Nair', 'CSE', 4, 'Sec-A')"
        )

    create_user(
        "aud_target",
        "TargetPass#123",
        "Student",
        "Meera Nair",
        student_id="STU_AUD1",
        db_path=db_file,
        actor_role="Admin",
        use_argon2=True,
    )

    upsert_faculty_exam_marks(
        "STU_AUD1",
        "CS401",
        "Mid-Sem",
        84.0,
        100.0,
        db_path=db_file,
        actor_username="prof_rao",
        actor_role="Teacher",
    )
    record_attendance(
        "STU_AUD1",
        "CS401",
        status="Present",
        session_date="2026-11-30",
        section="Sec-A",
        db_path=db_file,
        actor_username="prof_rao",
        actor_role="Teacher",
    )
    assert update_user_role(
        "aud_target",
        "Teacher",
        db_path=db_file,
        actor_role="Admin",
        actor_username="super_admin",
    ) is True

    logs = list_audit_logs(limit=20, db_path=db_file)
    actions = {(l["action"], l["actor_username"], l["target"]): l for l in logs}

    marks_log = actions[("Update Exam Marks", "prof_rao", "STU_AUD1")]
    assert marks_log["created_at"]
    assert "84.0/100.0" in marks_log["details"]

    att_log = actions[("Record Attendance", "prof_rao", "STU_AUD1")]
    assert att_log["created_at"]
    assert "Present" in att_log["details"]

    role_log = actions[("Change User Role", "super_admin", "aud_target")]
    assert role_log["created_at"]
    assert "Student -> Teacher" in role_log["details"]


def test_alembic_migrations_upgrade_and_downgrade_repeatable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Alembic migrations run cleanly and repeatably on a fresh SQLite DB."""
    mig_db = tmp_path / "alembic_test.db"
    monkeypatch.setenv("ALEMBIC_DATABASE_URL", f"sqlite:///{mig_db.as_posix()}")

    cfg = Config(str(ROOT_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT_DIR / "migrations"))

    command.upgrade(cfg, "head")
    conn = sqlite3.connect(str(mig_db))
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    conn.close()
    assert {"students", "subjects", "academic_records", "attendance_records", "users", "audit_logs", "alembic_version"}.issubset(tables)

    # Repeatable downgrade + re-upgrade
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    conn = sqlite3.connect(str(mig_db))
    tables_after = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    conn.close()
    assert "audit_logs" in tables_after
