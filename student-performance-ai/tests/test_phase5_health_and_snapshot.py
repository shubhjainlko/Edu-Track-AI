"""
tests/test_phase5_health_and_snapshot.py - Tests for Phase 5 DB health & snapshot diagnostics.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_system_health_summary_sqlite_and_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.db import get_system_health_summary, init_db, log_audit_event, upsert_student

    monkeypatch.delenv("DATABASE_URL", raising=False)
    db_file = tmp_path / "health_local.db"
    backup_dir = tmp_path / "backups"
    init_db(db_file)
    upsert_student({"student_id": "STU701", "full_name": "Kiran", "department": "CSE", "semester": 4}, db_path=db_file)
    log_audit_event("admin", "Admin", "Health Check", db_path=db_file)

    health = get_system_health_summary(db_path=db_file, create_backup=True, backup_dir=backup_dir)
    assert health["backend"] == "sqlite"
    assert health["connected"] is True
    assert health["status"] == "online"
    assert health["backup_supported"] is True
    assert health["db_size_bytes"] > 0
    assert health["table_counts"]["students"] == 1
    assert health["table_counts"]["audit_logs"] == 1
    assert health["backup_result"]["ok"] is True
    assert Path(health["backup_result"]["backup_path"]).exists()


def test_system_health_summary_postgresql_mocked_masks_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.db import create_sqlite_snapshot, get_system_health_summary

    secret_pwd = "SuperSecretPwd999"
    monkeypatch.setenv("DATABASE_URL", f"postgresql://admin:{secret_pwd}@db.prod.local:5432/edutrack")

    class _FakeCursor:
        def execute(self, sql: str, params=None):
            self._sql = sql
            return self

        def fetchone(self):
            return {"cnt": 42}

    class _FakeConn:
        def cursor(self):
            return _FakeCursor()

    @contextmanager
    def _fake_get_conn(_db_path=None):
        yield _FakeConn()

    with patch("src.db.init_db"), patch("src.db.get_connection", side_effect=_fake_get_conn):
        health = get_system_health_summary()
        snap = create_sqlite_snapshot()

    assert health["backend"] == "postgresql"
    assert health["connected"] is True
    assert health["backup_supported"] is False
    assert health["table_counts"]["students"] == 42
    assert secret_pwd not in str(health)
    assert snap["ok"] is False
    assert snap["backend"] == "postgresql"
