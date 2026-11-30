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
ROLE_PARENT = "Parent"
ROLE_GUARDIAN = "Guardian"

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
    ROLE_PARENT: {
        PERM_VIEW_OWN_REPORT,
        PERM_VIEW_OWN_DIAGNOSTICS,
    },
    ROLE_GUARDIAN: {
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
    if role in (ROLE_PARENT, ROLE_GUARDIAN):
        linked = {
            str(s).strip().upper()
            for s in ([actor.get("student_id")] + list(actor.get("linked_student_ids") or []))
            if s and str(s).strip()
        }
        return str(target_student_id).strip().upper() in linked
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
    if role in (ROLE_PARENT, ROLE_GUARDIAN):
        linked = {
            str(s).strip().upper()
            for s in ([actor.get("student_id")] + list(actor.get("linked_student_ids") or []))
            if s and str(s).strip()
        }
        if not linked:
            return []
        return [r for r in records if str(r.get("student_id", "")).strip().upper() in linked]
    return []


def require_admin_role(actor: Optional[Dict[str, Any]]) -> None:
    """Strictly require Admin role server-side; raises PermissionDeniedError otherwise."""
    if not isinstance(actor, dict) or str(actor.get("role", "")).strip() != ROLE_ADMIN:
        raise PermissionDeniedError("Admin privileges are required for this operation.")


def filter_rows_by_rls(
    actor: Optional[Dict[str, Any]],
    rows: List[Dict[str, Any]],
    student_id_key: str = "student_id",
    section_key: str = "section",
    subject_key: str = "subject_code",
) -> List[Dict[str, Any]]:
    """
    Enforce Row-Level Security (RLS) across cohort, marks, attendance, and export rows:
      - Admin: full access to all rows.
      - Teacher/Faculty: scoped to `actor['assigned_sections']` / `actor['assigned_subjects']`
        when configured, or full cohort if unassigned.
      - Student: strictly limited to rows matching `actor['student_id']`.
      - Unauthenticated/other: empty list (default-deny).
    """
    if not isinstance(actor, dict) or not rows:
        return []

    role = str(actor.get("role", "")).strip()
    if role == ROLE_ADMIN:
        return list(rows)

    if role == ROLE_STUDENT:
        own_id = str(actor.get("student_id") or "").strip().upper()
        if not own_id:
            return []
        return [
            r for r in rows
            if str(r.get(student_id_key, "")).strip().upper() == own_id
        ]

    if role == ROLE_TEACHER:
        sec_scope = {str(s).strip().upper() for s in (actor.get("assigned_sections") or []) if str(s).strip()}
        sub_scope = {str(s).strip().upper() for s in (actor.get("assigned_subjects") or []) if str(s).strip()}
        if not sec_scope and not sub_scope:
            return list(rows)
        filtered: List[Dict[str, Any]] = []
        for r in rows:
            if sec_scope and str(r.get(section_key, "")).strip().upper() not in sec_scope:
                continue
            if sub_scope and str(r.get(subject_key, "")).strip().upper() not in sub_scope:
                continue
            filtered.append(r)
        return filtered

    return []
