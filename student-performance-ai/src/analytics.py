"""
src/analytics.py - Privacy-Safe Feature & Workflow Usage Analytics for Edu Track AI.

Records non-PII usage events (page views, feature interactions, workflow completions)
in the cross-dialect `usage_events` table and provides Admin-only summary metrics.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    from src.db import get_connection, init_db, rows_to_dicts
except ImportError:
    from db import get_connection, init_db, rows_to_dicts

logger = logging.getLogger(__name__)

_PII_SENSITIVE_KEYS = {
    "password",
    "pwd",
    "secret",
    "token",
    "api_key",
    "email",
    "username",
    "full_name",
    "student_id",
}


def _sanitize_metadata(metadata: Optional[Dict[str, Any]]) -> str:
    """Strip any PII/secret keys before serializing event metadata."""
    if not isinstance(metadata, dict):
        return "{}"
    clean: Dict[str, Any] = {}
    for k, v in metadata.items():
        k_str = str(k).strip()
        if k_str.lower() in _PII_SENSITIVE_KEYS:
            continue
        clean[k_str] = str(v)[:120] if not isinstance(v, (int, float, bool)) else v
    return json.dumps(clean, ensure_ascii=True)


def track_event(
    event_name: str,
    category: str = "navigation",
    role: str = "Anonymous",
    page_or_feature: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Record a non-PII usage event safely without ever raising into the UI."""
    name_clean = str(event_name or "").strip()[:100]
    if not name_clean:
        return False
    try:
        init_db(db_path)
        meta_json = _sanitize_metadata(metadata)
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO usage_events (event_name, category, role, page_or_feature, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    name_clean,
                    str(category or "navigation")[:40],
                    str(role or "Anonymous")[:32],
                    str(page_or_feature or "")[:120],
                    meta_json,
                ),
            )
        return True
    except Exception as exc:
        logger.debug("Usage event skipped safely: %s", type(exc).__name__)
        return False


def get_analytics_summary(
    actor_role: str,
    limit: int = 25,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Return Admin-only non-sensitive usage telemetry summary."""
    if str(actor_role or "").strip() != "Admin":
        raise PermissionError("Access denied: only Admin can view platform usage telemetry.")

    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) AS cnt FROM usage_events")
        total_row = rows_to_dicts(cur)
        total = int(total_row[0]["cnt"]) if total_row else 0

        cur.execute(
            """
            SELECT category, COUNT(*) AS cnt
            FROM usage_events
            GROUP BY category
            ORDER BY cnt DESC
            """
        )
        by_cat = rows_to_dicts(cur)

        cur.execute(
            """
            SELECT page_or_feature, COUNT(*) AS cnt
            FROM usage_events
            WHERE page_or_feature IS NOT NULL AND page_or_feature != ''
            GROUP BY page_or_feature
            ORDER BY cnt DESC
            LIMIT 8
            """
        )
        top_features = rows_to_dicts(cur)

        cur.execute(
            """
            SELECT id, event_name, category, role, page_or_feature, created_at
            FROM usage_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        )
        recent = rows_to_dicts(cur)

    return {
        "total_events": total,
        "by_category": by_cat,
        "top_features": top_features,
        "recent_events": recent,
    }
