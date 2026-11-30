"""
src/error_tracking.py - Structured, Secret-Free Error Tracking for Edu Track AI.

Captures sanitized exception metadata in the cross-dialect `error_events` table
with optional external sink forwarding via `ERROR_TRACKING_DSN` / `SENTRY_DSN`
or an injectable sink callback for tests.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

try:
    from src.db import get_connection, init_db, rows_to_dicts
except ImportError:
    from db import get_connection, init_db, rows_to_dicts

logger = logging.getLogger(__name__)

_SECRET_RE = re.compile(r"(postgres(?:ql)?|mysql|sqlite)://[^\s\"']+|AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{16,}", re.IGNORECASE)
_TRACEBACK_RE = re.compile(r"Traceback \(most recent call last\):.*", re.DOTALL)


def sanitize_error_message(err: Any) -> str:
    """Strip connection URIs, API keys, and stack traces from an exception message."""
    raw = str(err or "").strip()
    raw = _TRACEBACK_RE.sub("", raw).strip()
    raw = _SECRET_RE.sub("[redacted]", raw)
    return raw[:300] if raw else "Unexpected runtime condition"


def is_external_sink_configured() -> bool:
    """Return True if ERROR_TRACKING_DSN or SENTRY_DSN is configured in environment."""
    return bool(os.getenv("ERROR_TRACKING_DSN", "").strip() or os.getenv("SENTRY_DSN", "").strip())


def capture_exception(
    err: Any,
    source: str = "app",
    severity: str = "error",
    status_code: int = 500,
    db_path: Optional[Union[str, Path]] = None,
    external_sink: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Capture a sanitized error event to the database (and optional external sink).
    Never raises into the caller.
    """
    err_type = type(err).__name__ if isinstance(err, BaseException) else "RuntimeNotice"
    msg = sanitize_error_message(err)
    payload = {
        "error_type": err_type[:80],
        "severity": str(severity or "error")[:20],
        "source": str(source or "app")[:80],
        "message_sanitized": msg,
        "status_code": int(status_code),
    }
    try:
        init_db(db_path)
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO error_events (error_type, severity, source, message_sanitized, status_code)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    payload["error_type"],
                    payload["severity"],
                    payload["source"],
                    payload["message_sanitized"],
                    payload["status_code"],
                ),
            )
    except Exception as db_exc:
        logger.debug("Error tracking DB write skipped safely: %s", type(db_exc).__name__)

    if external_sink is not None:
        try:
            external_sink(dict(payload))
        except Exception:
            pass

    return payload


def get_error_summary(
    actor_role: str,
    limit: int = 20,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Return Admin-only sanitized error summary metrics."""
    if str(actor_role or "").strip() != "Admin":
        raise PermissionError("Access denied: only Admin can view error tracking diagnostics.")

    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) AS cnt FROM error_events")
        total_row = rows_to_dicts(cur)
        total = int(total_row[0]["cnt"]) if total_row else 0

        cur.execute(
            """
            SELECT severity, COUNT(*) AS cnt
            FROM error_events
            GROUP BY severity
            ORDER BY cnt DESC
            """
        )
        by_sev = rows_to_dicts(cur)

        cur.execute(
            """
            SELECT id, error_type, severity, source, message_sanitized, status_code, created_at
            FROM error_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        )
        recent = rows_to_dicts(cur)

    return {
        "total_errors": total,
        "by_severity": by_sev,
        "recent_errors": recent,
        "external_sink_configured": is_external_sink_configured(),
    }
