"""
src/goals.py - Student Goal Setting & Target Progress Tracking for Edu Track AI.

Allows students to set target marks, attendance, or weekly study-hour goals,
log progress updates strictly for their own `student_id`, and share read-only
visibility with authorized Faculty, Admins, and linked Parents/Guardians.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    from src.db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts
    from src.security.rbac import can_access_student_data
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection, init_db, rows_to_dicts
    from security.rbac import can_access_student_data

ALLOWED_GOAL_TYPES = {"marks", "attendance", "study_hours"}


def _validate_goal_value(goal_type: str, value: float, label: str = "value") -> float:
    val = float(value)
    if goal_type in ("marks", "attendance"):
        if val < 0 or val > 100:
            raise ValueError(f"{goal_type} {label} ({val}) must be between 0 and 100.")
    elif goal_type == "study_hours":
        if val < 0 or val > 80:
            raise ValueError(f"study_hours {label} ({val}) must be between 0 and 80.")
    return round(val, 2)


def _assert_goal_write_access(actor: Optional[Dict[str, Any]], student_id: str) -> None:
    if actor is None:
        return
    role = str(actor.get("role") or "").strip()
    if role in ("Parent", "Guardian"):
        raise PermissionError("Parent/Guardian accounts have read-only access and cannot modify student goals.")
    if role == "Student":
        if not can_access_student_data(actor, student_id):
            raise PermissionError(f"Access denied: cannot modify goals for '{student_id}'.")
    elif role not in ("Admin", "Teacher", "Faculty"):
        raise PermissionError(f"Access denied for role '{role}'.")


def set_student_goal(
    student_id: str,
    goal_type: str,
    target_value: float,
    subject_code: Optional[str] = None,
    current_value: float = 0.0,
    milestone_note: str = "",
    actor: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Create a new target goal for `student_id` with ownership and bounds validation."""
    sid = str(student_id or "").strip()
    if not sid:
        raise ValueError("student_id is required.")
    _assert_goal_write_access(actor, sid)

    gtype = str(goal_type or "").strip().lower()
    if gtype not in ALLOWED_GOAL_TYPES:
        raise ValueError(f"Invalid goal_type '{goal_type}'. Allowed: {sorted(ALLOWED_GOAL_TYPES)}")

    t_val = _validate_goal_value(gtype, target_value, label="target_value")
    c_val = _validate_goal_value(gtype, current_value, label="current_value")
    if t_val <= 0:
        raise ValueError("target_value must be greater than 0.")
    status = "Achieved" if c_val >= t_val else "Active"
    subj = str(subject_code or "").strip().upper()

    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO student_goals (
                student_id, goal_type, subject_code, target_value, current_value, milestone_note, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (sid, gtype, subj, t_val, c_val, str(milestone_note or "")[:250], status),
        )
        goal_id = int(cur.lastrowid or 0)

    return {
        "id": goal_id,
        "student_id": sid,
        "goal_type": gtype,
        "subject_code": subj,
        "target_value": t_val,
        "current_value": c_val,
        "status": status,
        "progress_pct": min(100.0, round((c_val / t_val) * 100.0, 1)),
    }


def update_goal_progress(
    goal_id: int,
    current_value: float,
    milestone_note: Optional[str] = None,
    actor: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Update current progress on an existing student goal and auto-update Achieved status."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM student_goals WHERE id = ?", (int(goal_id),))
        rows = rows_to_dicts(cur)
        if not rows:
            raise KeyError(f"Goal id={goal_id} not found.")
        row = rows[0]
        _assert_goal_write_access(actor, str(row["student_id"]))

        gtype = str(row["goal_type"])
        c_val = _validate_goal_value(gtype, current_value, label="current_value")
        t_val = float(row["target_value"])
        new_status = "Achieved" if c_val >= t_val else "Active"
        note = str(milestone_note if milestone_note is not None else row.get("milestone_note") or "")[:250]

        conn.execute(
            """
            UPDATE student_goals
            SET current_value = ?, milestone_note = ?, status = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (c_val, note, new_status, int(goal_id)),
        )

    return {
        "id": int(goal_id),
        "student_id": str(row["student_id"]),
        "goal_type": gtype,
        "target_value": t_val,
        "current_value": c_val,
        "status": new_status,
        "progress_pct": min(100.0, round((c_val / max(t_val, 1e-6)) * 100.0, 1)),
    }


def list_student_goals(
    student_id: str,
    actor: Optional[Dict[str, Any]] = None,
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """List goals for `student_id` with progress percentages, enforcing RBAC ownership."""
    sid = str(student_id or "").strip()
    if not sid:
        return []
    if actor is not None and not can_access_student_data(actor, sid):
        raise PermissionError(f"Access denied: cannot view goals for '{sid}'.")

    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM student_goals WHERE student_id = ? ORDER BY id DESC", (sid,))
        rows = rows_to_dicts(cur)

    for r in rows:
        t_val = float(r.get("target_value") or 1.0)
        c_val = float(r.get("current_value") or 0.0)
        r["progress_pct"] = min(100.0, round((c_val / max(t_val, 1e-6)) * 100.0, 1))
    return rows
