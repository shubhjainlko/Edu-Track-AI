"""
src/security/rbac.py - Default-Deny Role-Based Access Control (RBAC) for Edu Track AI.

Enforces explicit permissions for Admin, Teacher, and Student roles, with
strict default-deny semantics on unknown roles, missing permissions, or
unauthorized cross-student data access.
"""

from typing import Any, Dict, List, Optional, Set

ROLE_ADMIN = "Admin"
ROLE_TEACHER = "Teacher"
ROLE_STUDENT = "Student"

PERM_SYSTEM_ADMIN = "system_admin"
PERM_MANAGE_USERS = "manage_users"
PERM_MANAGE_DATABASE = "manage_database"
PERM_VIEW_COHORT_ANALYTICS = "view_cohort_analytics"
PERM_MANAGE_STUDENTS = "manage_students"
PERM_MANAGE_ACADEMICS = "manage_academics"
PERM_VIEW_ALL_REPORTS = "view_all_reports"
PERM_EXPORT_REPORTS = "export_reports"
PERM_VIEW_OWN_REPORT = "view_own_report"
PERM_VIEW_OWN_DIAGNOSTICS = "view_own_diagnostics"
PERM_RUN_BATCH_PREDICTIONS = "run_batch_predictions"
PERM_MANAGE_INTERVENTIONS = "manage_interventions"

ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    ROLE_ADMIN: {
        PERM_SYSTEM_ADMIN,
        PERM_MANAGE_USERS,
        PERM_MANAGE_DATABASE,
        PERM_VIEW_COHORT_ANALYTICS,
        PERM_MANAGE_STUDENTS,
        PERM_MANAGE_ACADEMICS,
        PERM_VIEW_ALL_REPORTS,
        PERM_EXPORT_REPORTS,
        PERM_VIEW_OWN_REPORT,
        PERM_VIEW_OWN_DIAGNOSTICS,
        PERM_RUN_BATCH_PREDICTIONS,
        PERM_MANAGE_INTERVENTIONS,
    },
    ROLE_TEACHER: {
        PERM_VIEW_COHORT_ANALYTICS,
        PERM_MANAGE_STUDENTS,
        PERM_MANAGE_ACADEMICS,
        PERM_VIEW_ALL_REPORTS,
        PERM_EXPORT_REPORTS,
        PERM_VIEW_OWN_REPORT,
        PERM_VIEW_OWN_DIAGNOSTICS,
        PERM_RUN_BATCH_PREDICTIONS,
        PERM_MANAGE_INTERVENTIONS,
    },
    ROLE_STUDENT: {
        PERM_VIEW_OWN_REPORT,
        PERM_VIEW_OWN_DIAGNOSTICS,
    },
}


class PermissionDeniedError(PermissionError):
    """Raised when an actor lacks required role permissions or record ownership."""


def has_permission(role: Any, permission: str) -> bool:
    """Default-deny permission check for a role."""
    if not isinstance(role, str) or not isinstance(permission, str):
        return False
    allowed = ROLE_PERMISSIONS.get(role.strip())
    if not allowed:
        return False
    return permission in allowed


def require_permission(actor: Optional[Dict[str, Any]], permission: str) -> None:
    """Assert that `actor` holds `permission`; otherwise raise PermissionDeniedError."""
    if not isinstance(actor, dict):
        raise PermissionDeniedError("Authentication required: missing actor context.")
    role = actor.get("role")
    if not has_permission(role, permission):
        raise PermissionDeniedError(
            f"Access denied: role '{role}' lacks required permission '{permission}'."
        )


def can_access_student_data(actor: Optional[Dict[str, Any]], target_student_id: str) -> bool:
    """
    Verify whether `actor` is authorized to view `target_student_id` records.
    - Admin / Teacher: allowed across cohort.
    - Student: strictly restricted to own `student_id`.
    - Unknown / missing role: default-deny (False).
    """
    if not isinstance(actor, dict) or not target_student_id:
        return False
    role = str(actor.get("role", "")).strip()
    if role in (ROLE_ADMIN, ROLE_TEACHER):
        return True
    if role == ROLE_STUDENT:
        own_id = str(actor.get("student_id") or "").strip().upper()
        target_clean = str(target_student_id).strip().upper()
        return bool(own_id and own_id == target_clean)
    return False


def require_student_access(actor: Optional[Dict[str, Any]], target_student_id: str) -> None:
    """Enforce student-record ownership or educator privilege; raises PermissionDeniedError."""
    if not can_access_student_data(actor, target_student_id):
        raise PermissionDeniedError(
            f"Access denied for student record '{target_student_id}'."
        )


def filter_authorized_students(
    actor: Optional[Dict[str, Any]],
    records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Filter a list of student dicts down to those the actor is authorized to view."""
    if not isinstance(actor, dict) or not records:
        return []
    role = str(actor.get("role", "")).strip()
    if role in (ROLE_ADMIN, ROLE_TEACHER):
        return list(records)
    if role == ROLE_STUDENT:
        own_id = str(actor.get("student_id") or "").strip().upper()
        if not own_id:
            return []
        return [
            r for r in records
            if str(r.get("student_id", "")).strip().upper() == own_id
        ]
    return []
