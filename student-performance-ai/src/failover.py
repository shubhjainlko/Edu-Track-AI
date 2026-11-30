"""
src/failover.py - Database Read Failover & Subsystem Fault-Isolation for Edu Track AI.

Provides:
- `resolve_read_target(...)`: chooses READ_DATABASE_URL -> DATABASE_URL -> SQLite fallback.
- `execute_with_failover(...)`: runs primary/replica operation with transparent fallback.
- `get_failover_status()`: returns secret-free failover & subsystem health status for Admin UI.
"""

from __future__ import annotations

import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, TypeVar, Union

T = TypeVar("T")

_FAILOVER_LOCK = threading.Lock()
_FAILOVER_STATE: Dict[str, Any] = {
    "active_mode": "primary",
    "failover_count": 0,
    "last_failover_reason": "",
    "last_failover_at": None,
    "subsystems": {
        "auth": "healthy",
        "database": "healthy",
        "ml_predictions": "healthy",
        "recommendations": "healthy",
        "integrations": "healthy",
        "exports": "healthy",
    },
}


def set_subsystem_health(subsystem: str, status: str, reason: str = "") -> None:
    """Update health status (`healthy`, `degraded`, `failover`) for an isolated subsystem."""
    key = str(subsystem or "database").strip().lower()
    with _FAILOVER_LOCK:
        _FAILOVER_STATE["subsystems"][key] = str(status or "healthy")
        if status in ("degraded", "failover") and reason:
            _FAILOVER_STATE["last_failover_reason"] = str(reason)[:160]
            _FAILOVER_STATE["last_failover_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def record_failover_event(reason: str, mode: str = "failover") -> None:
    """Record a secret-free failover transition."""
    with _FAILOVER_LOCK:
        _FAILOVER_STATE["active_mode"] = mode
        _FAILOVER_STATE["failover_count"] = int(_FAILOVER_STATE.get("failover_count", 0)) + 1
        _FAILOVER_STATE["last_failover_reason"] = str(reason or "Primary/replica unavailable")[:160]
        _FAILOVER_STATE["last_failover_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        _FAILOVER_STATE["subsystems"]["database"] = mode


def reset_failover_state() -> None:
    """Reset in-memory failover telemetry (primarily for tests)."""
    with _FAILOVER_LOCK:
        _FAILOVER_STATE["active_mode"] = "primary"
        _FAILOVER_STATE["failover_count"] = 0
        _FAILOVER_STATE["last_failover_reason"] = ""
        _FAILOVER_STATE["last_failover_at"] = None
        for k in list(_FAILOVER_STATE["subsystems"].keys()):
            _FAILOVER_STATE["subsystems"][k] = "healthy"


def resolve_read_target(
    db_path: Optional[Union[str, Path]] = None,
    allow_sqlite_fallback: bool = True,
    probe_fn: Optional[Callable[[str], bool]] = None,
) -> Dict[str, Any]:
    """
    Determine the safest read database target without exposing raw credentials:
      1. `READ_DATABASE_URL` (read replica) if configured and healthy.
      2. `DATABASE_URL` (primary PostgreSQL) if configured and healthy.
      3. Local SQLite (`dataset/edutrack.db` or `db_path`) when fallback is allowed.
    """
    if db_path is not None and str(db_path).strip() and Path(str(db_path)).name != "edutrack.db":
        return {"backend": "sqlite", "target": "custom_sqlite", "mode": "primary"}

    read_url = os.getenv("READ_DATABASE_URL", "").strip()
    primary_url = os.getenv("DATABASE_URL", "").strip()

    if read_url:
        if probe_fn is None or probe_fn("replica"):
            return {"backend": "postgresql", "target": "read_replica", "mode": "replica"}
        record_failover_event("Read replica probe failed; failing over to primary/local.", mode="failover")

    if primary_url:
        if probe_fn is None or probe_fn("primary"):
            return {"backend": "postgresql", "target": "primary_postgres", "mode": "primary"}
        if allow_sqlite_fallback or os.getenv("EDUTRACK_ALLOW_SQLITE_FAILOVER", "0") == "1":
            record_failover_event("Primary PostgreSQL unreachable; using SQLite fallback.", mode="sqlite_fallback")
            return {"backend": "sqlite", "target": "sqlite_fallback", "mode": "sqlite_fallback"}

    return {"backend": "sqlite", "target": "local_sqlite", "mode": "primary"}


def execute_with_failover(
    primary_fn: Callable[[], T],
    fallback_fn: Optional[Callable[[], T]] = None,
    subsystem: str = "database",
    default: Any = None,
) -> Any:
    """
    Execute `primary_fn()`; on failure, isolate the fault, record a sanitized warning,
    and run `fallback_fn()` (or return `default`).
    """
    try:
        res = primary_fn()
        set_subsystem_health(subsystem, "healthy")
        return res
    except Exception as exc:
        err_type = type(exc).__name__
        if fallback_fn is not None:
            record_failover_event(f"{subsystem}: {err_type} -> fallback", mode="failover")
            try:
                fb_res = fallback_fn()
                set_subsystem_health(subsystem, "failover", reason=err_type)
                return fb_res
            except Exception as fb_exc:
                set_subsystem_health(subsystem, "degraded", reason=type(fb_exc).__name__)
                return default
        set_subsystem_health(subsystem, "degraded", reason=err_type)
        return default


def get_failover_status() -> Dict[str, Any]:
    """Return secret-free failover and subsystem isolation status for the Admin panel."""
    with _FAILOVER_LOCK:
        subsystems = dict(_FAILOVER_STATE["subsystems"])
        active_mode = _FAILOVER_STATE["active_mode"]
        failover_count = _FAILOVER_STATE["failover_count"]
        last_reason = _FAILOVER_STATE["last_failover_reason"]
        last_at = _FAILOVER_STATE["last_failover_at"]

    return {
        "primary_backend": "postgresql" if os.getenv("DATABASE_URL", "").strip() else "sqlite",
        "replica_configured": bool(os.getenv("READ_DATABASE_URL", "").strip()),
        "sqlite_fallback_enabled": True,
        "active_mode": active_mode,
        "failover_count": failover_count,
        "last_failover_reason": last_reason,
        "last_failover_at": last_at,
        "subsystems": subsystems,
    }
