"""Phase 4 (Horizontal & Vertical Scaling, Indexing, Partitioning, Sharding, Replication & Denormalization) tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.academic_manager import record_attendance, upsert_faculty_exam_marks
from src.db import get_connection, init_db
from src.db_scaling import (
    SCALING_INDEX_STATEMENTS,
    build_partition_ddl,
    ensure_scaling_indexes,
    get_replica_or_primary_target,
    get_shard_engine,
    refresh_student_performance_summary,
    resolve_shard_key,
)


def test_scaling_indexes_creation_idempotent(tmp_path: Path) -> None:
    """Verify all 8 scaling indexes are created idempotently in SQLite."""
    db_file = tmp_path / "phase4_indexes.db"
    res1 = ensure_scaling_indexes(db_path=db_file)
    res2 = ensure_scaling_indexes(db_path=db_file)
    assert res1["ok"] is True and res2["ok"] is True
    assert len(res1["indexes_ensured"]) == len(SCALING_INDEX_STATEMENTS)

    with get_connection(db_file) as conn:
        idx_names = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
    for expected_name, _ in SCALING_INDEX_STATEMENTS:
        assert expected_name in idx_names


def test_partition_ddl_generation() -> None:
    """Verify PostgreSQL range/list partition DDL generation for high-growth tables."""
    att_ddl = build_partition_ddl("attendance_records", strategy="range", partition_keys=["2025", "2026"])
    assert any("PARTITION BY RANGE (session_date)" in s for s in att_ddl)
    assert any("attendance_records_2026" in s for s in att_ddl)

    acad_list = build_partition_ddl("academic_records", strategy="list", partition_keys=["CS401", "MATH401"])
    assert any("PARTITION BY LIST (subject_code)" in s for s in acad_list)
    assert any("FOR VALUES IN ('CS401')" in s for s in acad_list)

    audit_ddl = build_partition_ddl("audit_logs", strategy="range", partition_keys=["2026"])
    assert any("PARTITION BY RANGE (created_at)" in s for s in audit_ddl)

    with pytest.raises(ValueError):
        build_partition_ddl("nonexistent_table")


def test_sharding_and_replica_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sqlalchemy")
    """Verify logical shard key routing, shard engine fallback, and replica metadata."""
    assert resolve_shard_key("Cluster-1") == "shard_1"
    assert resolve_shard_key("Cluster-5") == "shard_5"
    assert resolve_shard_key("Sec-B") == "shard_2"
    assert resolve_shard_key("STU1001").startswith("shard_")

    db_file = tmp_path / "phase4_shard.db"
    engine = get_shard_engine("shard_1", db_path=db_file)
    assert engine is not None

    monkeypatch.setenv("READ_DATABASE_URL", "postgresql://user:secret@replica:5432/db")
    rep = get_replica_or_primary_target()
    assert rep["target"] == "read_replica"
    assert rep["replica_configured"] is True


def test_denormalized_student_performance_summary_refresh(tmp_path: Path) -> None:
    """Verify student_performance_summary pre-aggregates attendance, marks, and risk."""
    db_file = tmp_path / "phase4_summary.db"
    init_db(db_file)
    with get_connection(db_file) as conn:
        conn.execute(
            """
            INSERT INTO subjects (subject_code, subject_name, department, semester)
            VALUES ('CS401', 'Algorithms', 'CSE', 4)
            """
        )
        conn.execute(
            """
            INSERT INTO students (student_id, full_name, department, semester, section)
            VALUES ('STU_S1', 'Asha Rao', 'CSE', 4, 'Sec-A'),
                   ('STU_S2', 'Vikram Sen', 'CSE', 4, 'Sec-B')
            """
        )

    upsert_faculty_exam_marks("STU_S1", "CS401", "Mid-Sem", 90.0, 100.0, db_path=db_file)
    record_attendance("STU_S1", "CS401", status="Present", session_date="2026-11-28", section="Sec-A", db_path=db_file)

    upsert_faculty_exam_marks("STU_S2", "CS401", "Mid-Sem", 30.0, 100.0, db_path=db_file)
    record_attendance("STU_S2", "CS401", status="Absent", session_date="2026-11-28", section="Sec-B", db_path=db_file)

    refreshed = refresh_student_performance_summary(db_path=db_file)
    assert refreshed == {"ok": True, "rows_refreshed": 2}

    with get_connection(db_file) as conn:
        rows = {
            r["student_id"]: dict(r)
            for r in conn.execute("SELECT * FROM student_performance_summary").fetchall()
        }
    assert rows["STU_S1"]["assessment_avg"] == 90.0
    assert rows["STU_S1"]["attendance_pct"] == 100.0
    assert rows["STU_S1"]["risk_indicator"] == "Low Risk"
    assert rows["STU_S2"]["assessment_avg"] == 30.0
    assert rows["STU_S2"]["risk_indicator"] == "High Risk"

    cap_doc = (ROOT_DIR / "deploy" / "CAP_AND_SCALING.md").read_text(encoding="utf-8")
    assert "Vertical Scaling" in cap_doc
    assert "Horizontal Scaling" in cap_doc
