"""
src/backup.py - Transaction-Safe SQLite Backup & Restore for Edu Track AI.

Uses Python's `sqlite3.Connection.backup()` API so backups and restores remain
transaction-safe even while Streamlit is actively serving concurrent reads/writes.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.db import get_db_path

_PKG_ROOT = Path(__file__).resolve().parent.parent


def _resolve_backup_dir(backup_dir: Union[str, Path] = "dataset/backups") -> Path:
    """Resolve backup directory path relative to package root when relative."""
    target = Path(backup_dir)
    if not target.is_absolute():
        target = _PKG_ROOT / target
    target.mkdir(parents=True, exist_ok=True)
    return target


def create_db_backup(
    db_path: Optional[Union[str, Path]] = None,
    backup_dir: Union[str, Path] = "dataset/backups",
    keep_last: int = 10,
    prefix: str = "edutrack_backup",
) -> Dict[str, Any]:
    """
    Create a transaction-safe SQLite backup using `Connection.backup()` and
    retain at most `keep_last` recent backup files.
    """
    src_db = get_db_path(db_path)
    if not src_db.exists():
        raise FileNotFoundError(f"Source database does not exist: {src_db}")

    dest_dir = _resolve_backup_dir(backup_dir)
    safe_prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", str(prefix or "edutrack_backup")).strip("_-") or "edutrack_backup"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    dest_file = dest_dir / f"{safe_prefix}_{stamp}.db"

    src_conn = sqlite3.connect(str(src_db))
    dest_conn = sqlite3.connect(str(dest_file))
    try:
        src_conn.backup(dest_conn)
    finally:
        dest_conn.close()
        src_conn.close()

    # Rotate older backups beyond keep_last
    pruned = 0
    if keep_last and keep_last > 0:
        backups = sorted(
            [p for p in dest_dir.glob("*.db") if p.is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old_file in backups[keep_last:]:
            try:
                old_file.unlink()
                pruned += 1
            except OSError:
                pass

    return {
        "ok": True,
        "backup_path": str(dest_file),
        "filename": dest_file.name,
        "size_bytes": dest_file.stat().st_size,
        "pruned": pruned,
    }


def list_db_backups(backup_dir: Union[str, Path] = "dataset/backups") -> List[Dict[str, Any]]:
    """List available SQLite backup files newest-first."""
    dest_dir = _resolve_backup_dir(backup_dir)
    files = sorted(
        [p for p in dest_dir.glob("*.db") if p.is_file()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    results: List[Dict[str, Any]] = []
    for p in files:
        stat = p.stat()
        results.append(
            {
                "filename": p.name,
                "path": str(p),
                "size_kb": round(stat.st_size / 1024.0, 1),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
        )
    return results


def verify_sqlite_backup(backup_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Verify SQLite backup integrity (`PRAGMA integrity_check`) and core table presence/counts.
    """
    target = Path(backup_path)
    if not target.exists():
        return {"ok": False, "integrity": "missing_file", "tables": [], "row_counts": {}}

    conn = sqlite3.connect(str(target))
    try:
        integrity_row = conn.execute("PRAGMA integrity_check;").fetchone()
        integrity_val = str(integrity_row[0]) if integrity_row else "unknown"
        tables = [
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
        ]
        core_tables = ("students", "users", "academic_records", "attendance_records", "audit_logs")
        row_counts: Dict[str, int] = {}
        for tbl in core_tables:
            if tbl in tables:
                cnt_row = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
                row_counts[tbl] = int(cnt_row[0]) if cnt_row else 0
        ok = integrity_val.lower() == "ok" and all(t in tables for t in ("students", "users"))
        return {
            "ok": ok,
            "integrity": integrity_val,
            "tables": tables,
            "row_counts": row_counts,
        }
    finally:
        conn.close()


def verify_postgres_recovery_readiness(db_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Verify database connectivity and core table readiness without exposing credentials.
    """
    from src.db import get_system_health_summary

    summary = get_system_health_summary(db_path=db_path)
    return {
        "ok": bool(summary.get("connected")),
        "backend": summary.get("backend"),
        "table_counts": summary.get("table_counts", {}),
    }


def restore_db_backup(
    backup_path: Union[str, Path],
    target_db_path: Optional[Union[str, Path]] = None,
    safety_backup_dir: Union[str, Path] = "dataset/backups",
) -> Dict[str, Any]:
    """
    Restore a SQLite backup into `target_db_path` using `Connection.backup()`,
    creating a safety backup of the current database first if it exists.
    """
    src_bak = Path(backup_path).resolve()
    if not src_bak.exists() or not src_bak.is_file():
        raise FileNotFoundError(f"Backup file not found: {src_bak}")
    if src_bak.suffix.lower() != ".db":
        raise ValueError("Invalid backup file: expected a '.db' SQLite backup file.")

    target_db = get_db_path(target_db_path)
    safety_path: Optional[str] = None
    if target_db.exists() and target_db.stat().st_size > 0:
        safety_res = create_db_backup(
            db_path=target_db,
            backup_dir=safety_backup_dir,
            keep_last=20,
            prefix="pre_restore_safety",
        )
        safety_path = safety_res["backup_path"]

    src_conn = sqlite3.connect(str(src_bak))
    dest_conn = sqlite3.connect(str(target_db))
    try:
        src_conn.backup(dest_conn)
    finally:
        dest_conn.close()
        src_conn.close()

    return {
        "ok": True,
        "restored_from": str(src_bak),
        "target_db": str(target_db),
        "safety_backup": safety_path,
    }
