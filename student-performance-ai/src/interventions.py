"""
interventions.py - Educator Intervention Tracker for Edu Track AI.

Provides parameterized SQL operations to log, retrieve, filter, and update
structured academic intervention records per student. All queries use
parameterized statements to prevent SQL injection.

Intervention statuses follow a clear lifecycle:
  Open → In Progress → Resolved | Cancelled

Interventions are framed as formative, supportive educator actions—not
punitive records. Every logged action should pair with a constructive note.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

try:
    from src.db import get_connection, get_db_path, init_db, log_audit_event, row_to_dict, rows_to_dicts
    from src.security.rbac import PERM_MANAGE_INTERVENTIONS, require_permission
except ImportError:
    from db import get_connection, get_db_path, init_db, log_audit_event, row_to_dict, rows_to_dicts
    from security.rbac import PERM_MANAGE_INTERVENTIONS, require_permission


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ALLOWED_STATUSES = {"Open", "In Progress", "Completed", "Resolved", "Cancelled"}
ALLOWED_HELPED_STATUSES = {"Pending", "Helped", "Partially Helped", "Did Not Help"}


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------
class InterventionError(Exception):
    """Base exception for intervention operations."""


class InterventionNotFoundError(InterventionError, KeyError):
    """Raised when an intervention ID does not exist."""


class InterventionValidationError(InterventionError, ValueError):
    """Raised when required fields are missing or invalid."""


# ---------------------------------------------------------------------------
# Core CRUD Operations
# ---------------------------------------------------------------------------

def log_intervention(
    student_id: str,
    action_taken: str,
    subject_code: Optional[str] = None,
    topic: Optional[str] = None,
    notes: Optional[str] = None,
    status: str = "Open",
    due_date: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
    actor_username: str = "educator",
    actor_role: str = "Teacher",
    write_audit: bool = True,
    actor: Optional[Dict[str, Any]] = None,
) -> int:
    """
    Log a new educator intervention for a specific student.

    Args:
        student_id: Target student identifier (e.g., 'STU1001'). Required.
        action_taken: Brief description of intervention (e.g., 'Scheduled 1-on-1 tutoring'). Required.
        subject_code: Optional subject scope (e.g., 'CS101').
        topic: Optional topic scope (e.g., 'Binary Trees').
        notes: Supplementary advisor notes providing context and next steps.
        status: Initial lifecycle status ('Open', 'In Progress', 'Resolved', 'Cancelled').
        due_date: Target resolution date in ISO format YYYY-MM-DD.
        db_path: Optional path override for the SQLite database.

    Returns:
        int: Inserted row ID of the new intervention record.

    Raises:
        InterventionValidationError: If student_id or action_taken are blank, or status is invalid.
    """
    if actor is not None:
        require_permission(actor, PERM_MANAGE_INTERVENTIONS)
    if not student_id or not str(student_id).strip():
        raise InterventionValidationError("'student_id' is required and cannot be blank.")
    if not action_taken or not str(action_taken).strip():
        raise InterventionValidationError("'action_taken' is required and cannot be blank.")
    status_clean = str(status).strip()
    if status_clean not in ALLOWED_STATUSES:
        raise InterventionValidationError(
            f"Invalid status '{status_clean}'. Allowed: {sorted(ALLOWED_STATUSES)}"
        )

    sid = str(student_id).strip()
    action = str(action_taken).strip()
    code = str(subject_code).strip().upper() if subject_code and str(subject_code).strip() else None
    topic_clean = str(topic).strip() if topic and str(topic).strip() else None
    notes_clean = str(notes).strip() if notes and str(notes).strip() else None
    due = str(due_date).strip() if due_date and str(due_date).strip() else None

    resolved = get_db_path(db_path)
    init_db(resolved)

    sql = """
    INSERT INTO interventions
        (student_id, subject_code, topic, action_taken, notes, status, due_date)
    VALUES
        (?, ?, ?, ?, ?, ?, ?);
    """
    with get_connection(resolved) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, (sid, code, topic_clean, action, notes_clean, status_clean, due))
        new_id = int(cursor.lastrowid)
    if write_audit:
        log_audit_event(
            actor_username=actor_username,
            actor_role=actor_role,
            action="Log Intervention",
            target=sid,
            details=f"#{new_id} [{status_clean}] {action}",
            db_path=resolved,
        )
    return new_id


def get_intervention(
    intervention_id: int,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Retrieve a single intervention record by its primary key.

    Args:
        intervention_id: Row ID of the target intervention.
        db_path: Optional database path override.

    Returns:
        Dict[str, Any]: Intervention record as a dictionary.

    Raises:
        InterventionNotFoundError: If no record exists with the given ID.
    """
    resolved = get_db_path(db_path)
    init_db(resolved)
    with get_connection(resolved) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM interventions WHERE id = ? LIMIT 1;", (int(intervention_id),))
        row = cursor.fetchone()
    if not row:
        raise InterventionNotFoundError(f"Intervention with id={intervention_id} does not exist.")
    return row_to_dict(row, cursor)


def filter_interventions(
    student_id: Optional[str] = None,
    subject_code: Optional[str] = None,
    status: Optional[str] = None,
    due_before: Optional[str] = None,
    due_after: Optional[str] = None,
    department: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
    actor: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieve intervention records with composable filters using parameterized SQL.

    All filter parameters are optional and combined as AND conditions.
    """
    if actor is not None:
        require_permission(actor, PERM_MANAGE_INTERVENTIONS)
    if status and status not in ALLOWED_STATUSES:
        raise InterventionValidationError(
            f"Invalid status filter '{status}'. Allowed: {sorted(ALLOWED_STATUSES)}"
        )

    resolved = get_db_path(db_path)
    init_db(resolved)

    conditions: List[str] = []
    params: List[Any] = []

    if student_id and str(student_id).strip():
        conditions.append("i.student_id = ?")
        params.append(str(student_id).strip())

    if subject_code and str(subject_code).strip():
        conditions.append("i.subject_code = ?")
        params.append(str(subject_code).strip().upper())

    if status:
        conditions.append("i.status = ?")
        params.append(status.strip())

    if department and str(department).strip() and str(department).strip() != "All":
        conditions.append("LOWER(COALESCE(s.department, '')) = LOWER(?)")
        params.append(str(department).strip())

    if due_before and str(due_before).strip():
        conditions.append("i.due_date <= ?")
        params.append(str(due_before).strip())

    if due_after and str(due_after).strip():
        conditions.append("i.due_date >= ?")
        params.append(str(due_after).strip())

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
    SELECT i.*, s.department AS department
    FROM interventions i
    LEFT JOIN students s ON i.student_id = s.student_id
    {where_clause}
    ORDER BY
        CASE i.status
            WHEN 'Open' THEN 1
            WHEN 'In Progress' THEN 2
            WHEN 'Completed' THEN 3
            WHEN 'Resolved' THEN 4
            WHEN 'Cancelled' THEN 5
            ELSE 6
        END ASC,
        i.due_date ASC NULLS LAST,
        i.created_at DESC;
    """

    with get_connection(resolved) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, params)
        return rows_to_dicts(cursor)


def update_intervention(
    intervention_id: int,
    db_path: Optional[Union[str, Path]] = None,
    actor_username: str = "educator",
    actor_role: str = "Teacher",
    write_audit: bool = True,
    actor: Optional[Dict[str, Any]] = None,
    **updates: Any,
) -> bool:
    """
    Update one or more fields of an existing intervention record.
    Automatically refreshes `updated_at` timestamp.

    Args:
        intervention_id: Primary key of the intervention to update.
        db_path: Optional database path override.
        **updates: Keyword arguments with field names and new values.
            Allowed fields: status, action_taken, notes, subject_code, topic, due_date.

    Returns:
        bool: True if the record was updated; False if no matching row was found.

    Raises:
        InterventionValidationError: If no valid update fields are provided or status is invalid.
        InterventionNotFoundError: If the intervention_id does not exist.
    """
    if actor is not None:
        require_permission(actor, PERM_MANAGE_INTERVENTIONS)
    ALLOWED_FIELDS = {
        "status",
        "action_taken",
        "notes",
        "subject_code",
        "topic",
        "due_date",
        "helped_status",
        "follow_up_notes",
    }
    invalid = set(updates.keys()) - ALLOWED_FIELDS
    if invalid:
        raise InterventionValidationError(
            f"Invalid update fields: {invalid}. Allowed: {ALLOWED_FIELDS}"
        )
    if not updates:
        raise InterventionValidationError("No update fields provided.")

    # Validate status value if being updated
    if "status" in updates:
        st = str(updates["status"]).strip()
        if st not in ALLOWED_STATUSES:
            raise InterventionValidationError(
                f"Invalid status '{st}'. Allowed: {sorted(ALLOWED_STATUSES)}"
            )
        updates["status"] = st

    if "helped_status" in updates:
        hs = str(updates["helped_status"]).strip()
        if hs not in ALLOWED_HELPED_STATUSES:
            raise InterventionValidationError(
                f"Invalid helped_status '{hs}'. Allowed: {sorted(ALLOWED_HELPED_STATUSES)}"
            )
        updates["helped_status"] = hs

    resolved = get_db_path(db_path)
    init_db(resolved)

    # Verify record exists
    with get_connection(resolved) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM interventions WHERE id = ? LIMIT 1;", (int(intervention_id),))
        if not cursor.fetchone():
            raise InterventionNotFoundError(
                f"Intervention with id={intervention_id} does not exist."
            )

    assignments: List[str] = []
    params: List[Any] = []
    for field, val in updates.items():
        assignments.append(f"{field} = ?")
        if val is None:
            params.append(None)
        elif field == "subject_code" and val:
            params.append(str(val).strip().upper())
        else:
            params.append(str(val).strip() if val else None)

    assignments.append("updated_at = CURRENT_TIMESTAMP")
    params.append(int(intervention_id))

    sql = f"UPDATE interventions SET {', '.join(assignments)} WHERE id = ?;"

    with get_connection(resolved) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, params)
        updated = cursor.rowcount > 0
    if updated and write_audit:
        log_audit_event(
            actor_username=actor_username,
            actor_role=actor_role,
            action="Update Intervention",
            target=f"intervention:{intervention_id}",
            details=", ".join(f"{k}={v}" for k, v in updates.items()),
            db_path=resolved,
        )
    return updated


def delete_intervention(
    intervention_id: int,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """
    Permanently delete an intervention record by its primary key.

    Args:
        intervention_id: Row ID to delete.
        db_path: Optional database path override.

    Returns:
        bool: True if deleted; False if no record found.
    """
    resolved = get_db_path(db_path)
    init_db(resolved)
    with get_connection(resolved) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM interventions WHERE id = ?;", (int(intervention_id),))
        return cursor.rowcount > 0


def get_intervention_summary(
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Aggregate intervention counts across the full cohort grouped by status.

    Returns:
        Dict[str, Any]: Total count and per-status breakdown.
    """
    resolved = get_db_path(db_path)
    init_db(resolved)

    sql = """
    SELECT status, COUNT(*) AS cnt
    FROM interventions
    GROUP BY status;
    """
    with get_connection(resolved) as conn:
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = rows_to_dicts(cursor)

    breakdown: Dict[str, int] = {s: 0 for s in ALLOWED_STATUSES}
    for row in rows:
        breakdown[row["status"]] = int(row["cnt"])

    total = sum(breakdown.values())
    return {"total": total, "by_status": breakdown}
