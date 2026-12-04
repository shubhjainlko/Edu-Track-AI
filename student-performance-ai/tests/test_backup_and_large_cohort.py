"""Tests for SQLite transaction-safe backup/restore and 1,000-student / 5-cluster / 15-teacher seeding."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.generate_large_cohort import build_large_cohort_df, seed_large_cohort
from src.academic_manager import get_faculty_records
from src.backup import create_db_backup, list_db_backups, restore_db_backup
from src.db import get_connection, init_db


def test_sqlite_backup_rotation_and_restore(tmp_path: Path) -> None:
    """Verify Connection.backup() creates valid backups, rotates keep_last, and restores with a safety copy."""
    db_file = tmp_path / "live.db"
    bak_dir = tmp_path / "backups"
    init_db(db_file)
    with get_connection(db_file) as conn:
        conn.execute(
            "INSERT INTO students (student_id, full_name, department, semester, status) VALUES ('STU_BAK1', 'Backup Test', 'CSE', 4, 'Active')"
        )

    b1 = create_db_backup(db_path=db_file, backup_dir=bak_dir, keep_last=2)
    b2 = create_db_backup(db_path=db_file, backup_dir=bak_dir, keep_last=2)
    b3 = create_db_backup(db_path=db_file, backup_dir=bak_dir, keep_last=2)
    assert b1["ok"] and b2["ok"] and b3["ok"]
    listed = list_db_backups(backup_dir=bak_dir)
    assert len(listed) == 2

    # Mutate live DB then restore from backup b3
    with get_connection(db_file) as conn:
        conn.execute("DELETE FROM students WHERE student_id = 'STU_BAK1'")

    restored = restore_db_backup(b3["backup_path"], target_db_path=db_file, safety_backup_dir=bak_dir)
    assert restored["ok"] is True
    assert restored["safety_backup"] is not None
    with get_connection(db_file) as conn:
        row = conn.execute("SELECT full_name FROM students WHERE student_id = 'STU_BAK1'").fetchone()
        assert row is not None and row["full_name"] == "Backup Test"


def test_generate_large_cohort_1000_students_and_15_teachers(tmp_path: Path) -> None:
    """Verify 1,000 students across 5 clusters (20 sections) and 15 Argon2id faculty accounts seed idempotently."""
    df = build_large_cohort_df()
    assert len(df) == 1000
    assert df["cluster_id"].nunique() == 5
    assert df["section"].nunique() == 20

    db_file = tmp_path / "large.db"
    res1 = seed_large_cohort(db_path=db_file, include_teachers=True)
    res2 = seed_large_cohort(db_path=db_file, include_teachers=True)

    assert res1["students_seeded"] == 1000
    assert res1["clusters"] == 5
    assert res1["sections"] == 20
    assert res1["teachers_seeded"] == 15
    assert res1["academic_records_added"] == 3000
    assert res1["attendance_records_added"] == 5000
    # Idempotent second run
    assert res2["teachers_seeded"] == 0
    assert res2["academic_records_added"] == 0

    with get_connection(db_file) as conn:
        t_rows = conn.execute(
            "SELECT username, password_hash, role, student_id FROM users WHERE role = 'Teacher'"
        ).fetchall()
        assert len(t_rows) == 15
        assert all(str(r["password_hash"]).startswith(("$argon2id$", "$scrypt_fallback$")) and r["student_id"] is None for r in t_rows)

    rec = get_faculty_records(cluster_id="Cluster-2", section="C2-Sec-A", limit=25, db_path=db_file)
    assert len(rec["attendance_records"]) > 0
    assert len(rec["marks_records"]) > 0
