"""
src/cap_policy.py - CAP Theorem & Partition-Tolerance Policy for Edu Track AI.

Explicitly separates:
- CP (Consistency-first) operations: auth, marks/attendance writes, user admin, audit_logs.
  During a database partition, unsafe partial writes are rejected cleanly.
- AP (Availability / Graceful Degradation) operations: read-only dashboards, recommendations,
  analytics, and study materials. During a transient partition, cached/stale reads are served
  with `stale=True` when `cache_available=True`.
"""

from __future__ import annotations

from typing import Any, Dict

CP_OPERATIONS = frozenset(
    {
        "auth_login",
        "auth_password_reset",
        "marks_write",
        "attendance_write",
        "intervention_write",
        "user_admin",
        "audit_write",
    }
)

AP_OPERATIONS = frozenset(
    {
        "dashboard_read",
        "recommendations_read",
        "analytics_read",
        "study_materials_read",
        "export_cached_read",
    }
)


def evaluate_partition_mode(
    operation_type: str,
    is_partitioned: bool,
    cache_available: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate CAP partition-handling policy for `operation_type`.

    Returns:
        Dict with keys:
          - `mode`: `'CP'` or `'AP'`
          - `allowed`: bool (whether the operation may proceed)
          - `stale`: bool (True when serving cached data during an AP partition)
          - `action`: `'allow'`, `'serve_cached'`, or `'reject_503'`
          - `reason`: human-readable explanation
    """
    op = str(operation_type or "").strip().lower()
    if op in CP_OPERATIONS:
        mode = "CP"
    elif op in AP_OPERATIONS:
        mode = "AP"
    else:
        # Default-safe: unknown mutating/unspecified operations default to CP
        mode = "CP" if ("write" in op or "auth" in op or "admin" in op or "delete" in op) else "AP"

    if not is_partitioned:
        return {
            "mode": mode,
            "allowed": True,
            "stale": False,
            "action": "allow",
            "reason": "Database healthy; normal operation.",
        }

    if mode == "CP":
        return {
            "mode": "CP",
            "allowed": False,
            "stale": False,
            "action": "reject_503",
            "reason": (
                f"Partition active: rejecting '{op}' under Consistency-First (CP) policy "
                "to prevent split-brain or partial writes."
            ),
        }

    # AP mode under partition
    if cache_available:
        return {
            "mode": "AP",
            "allowed": True,
            "stale": True,
            "action": "serve_cached",
            "reason": (
                f"Partition active: serving cached data for '{op}' under Availability (AP) policy "
                "(marked stale until primary reconnects)."
            ),
        }

    return {
        "mode": "AP",
        "allowed": False,
        "stale": False,
        "action": "reject_503",
        "reason": f"Partition active and no cached snapshot is available for '{op}'.",
    }
