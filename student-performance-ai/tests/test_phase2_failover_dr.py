"""Phase 2 (Fault Tolerance, Failover & Disaster Recovery) pytest suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.backup import create_db_backup, verify_postgres_recovery_readiness, verify_sqlite_backup
from src.db import get_read_connection, init_db
from src.failover import (
    execute_with_failover,
    get_failover_status,
    reset_failover_state,
    resolve_read_target,
)


def test_subsystem_isolation_and_failover_execution() -> None:
    """Verify subsystem faults are isolated and fall back cleanly without crashing."""
    reset_failover_state()

    def _broken_integrations():
        raise ConnectionError("External API timeout")

    res = execute_with_failover(
        _broken_integrations,
        fallback_fn=lambda: {"source": "fallback", "items": []},
        subsystem="integrations",
    )
    assert res == {"source": "fallback", "items": []}

    status = get_failover_status()
    assert status["subsystems"]["integrations"] == "failover"
    assert status["subsystems"]["auth"] == "healthy"
    assert status["subsystems"]["ml_predictions"] == "healthy"
    assert status["failover_count"] >= 1


def test_failover_routing_and_get_read_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify READ_DATABASE_URL -> DATABASE_URL -> SQLite fallback routing."""
    reset_failover_state()
    monkeypatch.setenv("READ_DATABASE_URL", "postgresql://user:secret@replica.invalid:5432/db")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secret@primary.invalid:5432/db")

    # Replica fails, primary succeeds
    target1 = resolve_read_target(probe_fn=lambda role: role == "primary")
    assert target1["backend"] == "postgresql"
    assert target1["target"] == "primary_postgres"

    # Both replica and primary fail -> SQLite fallback
    target2 = resolve_read_target(probe_fn=lambda _role: False)
    assert target2["backend"] == "sqlite"
    assert target2["target"] == "sqlite_fallback"

    # Verify get_read_connection falls back cleanly to local SQLite
    db_file = tmp_path / "failover_read.db"
    init_db(db_file)
    with get_read_connection(db_path=db_file, allow_sqlite_fallback=True) as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM students").fetchone()
        assert row is not None


def test_disaster_recovery_backup_verification_and_runbook(tmp_path: Path) -> None:
    """Verify SQLite backup integrity check, readiness summary, and DR runbook."""
    db_file = tmp_path / "dr_source.db"
    backup_dir = tmp_path / "backups"
    init_db(db_file)

    snap = create_db_backup(db_path=db_file, backup_dir=backup_dir, keep_last=5)
    assert snap["ok"] is True

    verified = verify_sqlite_backup(snap["backup_path"])
    assert verified["ok"] is True
    assert verified["integrity"] == "ok"
    assert "students" in verified["tables"]
    assert "users" in verified["tables"]

    readiness = verify_postgres_recovery_readiness(db_path=db_file)
    assert readiness["ok"] is True
    assert "students" in readiness["table_counts"]

    runbook = ROOT_DIR / "deploy" / "DISASTER_RECOVERY.md"
    assert runbook.exists()
    rb_text = runbook.read_text(encoding="utf-8")
    assert "RPO" in rb_text and "RTO" in rb_text
    assert "Argon2id" in rb_text
