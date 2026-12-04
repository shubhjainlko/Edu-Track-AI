"""
tests/test_security_hardening.py - Security & Database Hardening Verification Tests.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.backup import create_db_backup, restore_db_backup
from src.code_runner import MAX_CODE_CHARS, _build_sandbox_env, execute_code
from src.db import _normalize_database_url, get_connection, init_db, resolve_database_config
from src.study_materials import StudyMaterialValidationError, validate_upload_payload


def test_code_runner_strips_sensitive_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://admin:SuperSecret@db.example.com/prod")
    monkeypatch.setenv("SMTP_PASSWORD", "mail-secret-123")
    monkeypatch.setenv("EDUTRACK_MASTER_KEY", "00" * 32)
    monkeypatch.setenv("PISTON_API_URL", "https://piston.example.com")

    sandbox_env = _build_sandbox_env()
    assert "DATABASE_URL" not in sandbox_env
    assert "SMTP_PASSWORD" not in sandbox_env
    assert "EDUTRACK_MASTER_KEY" not in sandbox_env
    assert "PISTON_API_URL" not in sandbox_env

    res = execute_code(
        "python",
        "import os\nprint(os.environ.get('DATABASE_URL', 'REDACTED'))\nprint(os.environ.get('SMTP_PASSWORD', 'REDACTED'))",
    )
    assert res["ok"] is True
    assert "SuperSecret" not in res["stdout"]
    assert "mail-secret-123" not in res["stdout"]
    assert res["stdout"].strip().splitlines() == ["REDACTED", "REDACTED"]


def test_code_runner_rejects_oversized_payload() -> None:
    res = execute_code("python", "a = 1\n" * (MAX_CODE_CHARS // 5 + 100))
    assert res["ok"] is False
    assert res["status"] == "payload_too_large"


def test_code_runner_rejects_invalid_piston_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PISTON_API_URL", "file:///etc/passwd")
    from src import code_runner

    monkeypatch.setattr(code_runner, "_run_compiled_local", lambda *args, **kwargs: None)
    res = execute_code("c", "int main(){return 0;}")
    assert res["ok"] is False
    assert res["status"] == "api_error"


def test_db_url_normalization_and_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _normalize_database_url("postgres://u:p@host:5432/db") == "postgresql+psycopg2://u:p@host:5432/db"
    assert _normalize_database_url("postgresql://u:p@host/db") == "postgresql+psycopg2://u:p@host/db"
    with pytest.raises(ValueError):
        _normalize_database_url("http://evil.example.com/db")

    monkeypatch.setenv("DATABASE_URL", "postgresql://user:TopSecretPass@db.example.com:5432/edutrack")
    cfg = resolve_database_config(custom_path=None)
    assert cfg["backend"] == "postgresql"
    assert "TopSecretPass" not in cfg["masked_url"]
    assert "***" in cfg["masked_url"]


def test_backup_sanitizes_prefix_and_rejects_non_db_restore(tmp_path: Path) -> None:
    db_file = tmp_path / "test_sec.db"
    init_db(db_file)
    with get_connection(db_file) as conn:
        conn.execute("SELECT 1;")

    backup_dir = tmp_path / "backups"
    res = create_db_backup(db_path=db_file, backup_dir=backup_dir, prefix="../../escape_attempt")
    created_path = Path(res["backup_path"]).resolve()
    assert created_path.parent == backup_dir.resolve()
    assert ".." not in created_path.name

    bad_file = tmp_path / "not_a_db.txt"
    bad_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        restore_db_backup(bad_file, target_db_path=db_file, safety_backup_dir=backup_dir)


def test_study_material_upload_blocks_traversal_and_fake_pdf() -> None:
    with pytest.raises(StudyMaterialValidationError):
        validate_upload_payload("../../etc/passwd.pdf", "application/pdf", b"%PDF-1.4\nvalid")

    with pytest.raises(StudyMaterialValidationError):
        validate_upload_payload("malware.exe", "application/octet-stream", b"MZ...")

    with pytest.raises(StudyMaterialValidationError):
        validate_upload_payload("spoofed.pdf", "application/pdf", b"<html>not a pdf</html>")


def test_gitignore_excludes_sensitive_artifacts() -> None:
    gitignore_text = (PKG_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("*.db", "*.db.bak", "dataset/backups/", "dataset/uploads/", ".env"):
        assert pattern in gitignore_text
